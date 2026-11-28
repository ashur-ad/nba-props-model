"""Does the model predict where the 10 AM line moves by tip-off, using only 10 AM information?

Setup (2026-27 season, the one with morning line snapshots):
  - Model is fit on games before each month (tip-time features; outcomes are known).
  - Predictions use features frozen at 9:45 AM ET: game logs through yesterday
    and the 9:45 AM injury report. Nothing posted later is visible.
  - For comparison, the same model with tip-time features (the leaky version).
Scored on:
  1. Line-move prediction: corr(model - open, close - open) and hit rate on big disagreements.
  2. Closing line value (CLV): bet at the best 10 AM price when the model sees edge,
     measure the bet's fair probability at the close vs the price taken.
  3. ROI of those paper bets, with a bootstrap 90% CI.
Output: reports/open_test.md
"""
from pathlib import Path

import numpy as np
import pandas as pd

from market import decimal, implied
from market_backtest import KMAX, boot_ci, p_over
from model import STATS, PropModel

ROOT = Path(__file__).resolve().parents[1]


def cdfs_for(feats_pred: pd.DataFrame, feats_train: pd.DataFrame, keys: pd.DataFrame):
    df = feats_pred.merge(keys, on=["GAME_ID", "PLAYER_ID"])
    df = df[(df.PLAYED == 1) & df.F_MIN_EW15.notna()].reset_index(drop=True)
    out = {s: np.zeros((len(df), KMAX)) for s in STATS}
    for m in pd.period_range(df.GAME_DATE.min(), df.GAME_DATE.max(), freq="M"):
        mask = ((df.GAME_DATE >= m.start_time) & (df.GAME_DATE <= m.end_time)).to_numpy()
        if not mask.any():
            continue
        model = PropModel().fit(feats_train[feats_train.GAME_DATE < m.start_time])
        sims = model.simulate(df[mask], n_sims=4000, seed=m.ordinal)
        n = mask.sum()
        for s in STATS:
            x = np.clip(sims[s], 0, KMAX - 1) + (np.arange(n) * KMAX)[:, None]
            c = np.bincount(x.ravel(), minlength=n * KMAX).reshape(n, KMAX)
            out[s][mask] = np.cumsum(c, axis=1) / 4000
    return df[["GAME_ID", "PLAYER_ID"] + STATS], out


def run():
    tip = pd.read_parquet(ROOT / "data" / "features.parquet")
    morning = pd.read_parquet(ROOT / "data" / "features_morning.parquet")
    mkt = pd.read_parquet(ROOT / "data" / "odds" / "market.parquet")
    mkt = mkt[mkt.PLAYER_ID.notna()].copy()
    mkt["PLAYER_ID"] = mkt.PLAYER_ID.astype(int)
    k = ["event_id", "STAT", "NAME"]
    o, c = mkt[mkt.snapshot == "open"], mkt[mkt.snapshot == "close"]
    j = o.merge(c[k + ["mkt_line", "mkt_p_over"]], on=k, suffixes=("_o", "_c"))
    keys = j[["GAME_ID", "PLAYER_ID"]].drop_duplicates()

    results = {}
    for label, feats in [("morning (clean)", morning), ("tip-off (leaky)", tip)]:
        rows, cd = cdfs_for(feats, tip, keys)
        rows["ROW"] = np.arange(len(rows))
        d = j.merge(rows, on=["GAME_ID", "PLAYER_ID"])
        d["model_o"] = [p_over(cd[s][r], L) for s, r, L in zip(d.STAT, d.ROW, d.mkt_line_o)]
        results[label] = d

    off = pd.read_parquet(ROOT / "data" / "odds" / "offers.parquet")
    off = off[off.PLAYER_ID.notna()].drop(columns=["mkt_line"], errors="ignore")
    off_o = off[off.snapshot == "open"]

    lines = ["# Opening-line test (10 AM ET lines, 2026-27 season)", "",
             "Model inputs frozen at 9:45 AM ET (game logs through yesterday plus the 9:45 AM injury report), "
             "compared with the same model using tip-time inputs.", ""]
    for label, d in results.items():
        same = d.mkt_line_o == d.mkt_line_c
        # market move measured at the opening line: change in fair P(over) when the line held,
        # otherwise the direction the line moved (line up = over became more likely)
        move = np.where(same, d.mkt_p_over_c - d.mkt_p_over_o, np.sign(d.mkt_line_c - d.mkt_line_o))
        gap = d.model_o - d.mkt_p_over_o
        corr = np.corrcoef(gap[same], move[same])[0, 1]
        moved = (move != 0) & (np.abs(gap) > 0.08)
        hit = (np.sign(gap) == np.sign(move))[moved].mean()

        # paper bets at the best 10 AM price where the model sees >= 5% EV, settled on the result,
        # and CLV = fair closing probability of the side taken minus the implied probability paid
        b = off_o.merge(d[k + ["mkt_line_o", "mkt_line_c", "mkt_p_over_c", "model_o", "PTS", "REB", "AST"]], on=k)
        b = b[b.line == b.mkt_line_o]
        best = b.groupby(k).agg(over=("over_price", "max"), under=("under_price", "max"),
                                model=("model_o", "first"), line=("mkt_line_o", "first"),
                                line_c=("mkt_line_c", "first"), p_c=("mkt_p_over_c", "first"),
                                PTS=("PTS", "first"), REB=("REB", "first"), AST=("AST", "first")).reset_index()
        best["actual"] = [r[s] for r, s in zip(best[STATS].to_dict("records"), best.STAT)]
        ev_o = best.model * decimal(best.over) - 1
        ev_u = (1 - best.model) * decimal(best.under) - 1
        best["side"] = np.where(ev_o >= ev_u, "over", "under")
        best["ev"] = np.maximum(ev_o, ev_u)
        bets = best[(best.ev >= 0.05) & (best.actual != best.line)].copy()
        win = np.where(bets.side == "over", bets.actual > bets.line, bets.actual < bets.line)
        price = np.where(bets.side == "over", bets.over, bets.under)
        bets["profit"] = np.where(win, decimal(price) - 1, -1.0)
        same_b = bets.line == bets.line_c
        fair_c = np.where(bets.side == "over", bets.p_c, 1 - bets.p_c)
        clv = (fair_c - implied(price))[same_b]
        lo, hi = boot_ci(bets.profit.to_numpy())
        clo, chi = boot_ci(clv) if len(clv) > 30 else (np.nan, np.nan)
        lines += [f"## {label}", "",
                  f"- Props with both a 10 AM and a closing line: {len(d):,}",
                  f"- Correlation between the model's disagreement at 10 AM and the market's move by close (line unchanged): **{corr:.3f}**",
                  f"- When the model disagreed by more than 8 points and the market moved: moved toward the model **{hit:.1%}** of the time (n = {moved.sum():,})",
                  f"- Paper bets at the best 10 AM price, model edge at least 5%: {len(bets):,} bets, ROI **{bets.profit.mean():+.1%}** (90% CI {lo:+.1%} to {hi:+.1%})",
                  f"- Closing line value on those bets (line unchanged, n = {len(clv):,}): average **{np.mean(clv):+.2%}** per bet (90% CI {clo:+.2%} to {chi:+.2%}); beat the close {np.mean(clv > 0):.0%} of the time",
                  ""]
        if label.startswith("morning"):
            seg = ["| Stat | Bets | ROI | Avg CLV |", "|---|---|---|---|"]
            for s in STATS:
                g = bets[bets.STAT == s]
                gc = clv[(bets.STAT == s)[same_b].to_numpy()] if len(clv) else np.array([])
                seg.append(f"| {s} | {len(g):,} | {g.profit.mean():+.1%} | {np.mean(gc):+.2%} |")
            lines += seg + [""]
    lines += ["Caveats: one partial season (about five weeks); the model is trained on tip-time features "
              "and applied to morning features; 19% of team-games had no injury report filed by 9:45 AM."]
    (ROOT / "reports" / "open_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
