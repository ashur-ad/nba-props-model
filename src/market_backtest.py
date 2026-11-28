"""Score the model against real sportsbook lines (walk-forward, refit monthly).

Questions answered, each out of sample:
  1. Accuracy: Brier and log loss of model vs the de-vigged closing market at the consensus line.
  2. Does the model add information? Logistic regression of the outcome on
     logit(market) and logit(model), fit on one season and checked on the next.
  3. Paper betting: take a prop only when the model's expected value at the
     best available book price clears a threshold. ROI with bootstrap 90% CI.
     (A research measurement, not a recommendation to bet; no bets are placed.)
Pushes (integer lines landing exactly) are dropped.
Output: reports/market_summary.md, reports/market_calibration.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from model import STATS, PropModel
from market import decimal

ROOT = Path(__file__).resolve().parents[1]
KMAX = 81


def model_cdfs():
    """Walk-forward simulated CDFs for every player-game that has a market line."""
    full = pd.read_parquet(ROOT / "data" / "features.parquet")
    mkt = pd.read_parquet(ROOT / "data" / "odds" / "market.parquet")
    keys = mkt.dropna(subset=["PLAYER_ID"])[["GAME_ID", "PLAYER_ID"]].drop_duplicates()
    keys["PLAYER_ID"] = keys.PLAYER_ID.astype(int)
    df = full.merge(keys, on=["GAME_ID", "PLAYER_ID"])
    df = df[(df.PLAYED == 1) & df.F_MIN_EW15.notna()]
    out_rows, out_cdf = [], {s: [] for s in STATS}
    for m in pd.period_range(df.GAME_DATE.min(), df.GAME_DATE.max(), freq="M"):
        test = df[(df.GAME_DATE >= m.start_time) & (df.GAME_DATE <= m.end_time)]
        if test.empty:
            continue
        model = PropModel().fit(full[full.GAME_DATE < m.start_time])
        n_sims = 4000
        sims = model.simulate(test, n_sims=n_sims, seed=m.ordinal)
        for s in STATS:
            x = np.clip(sims[s], 0, KMAX - 1) + (np.arange(len(test)) * KMAX)[:, None]
            counts = np.bincount(x.ravel(), minlength=len(test) * KMAX).reshape(len(test), KMAX)
            out_cdf[s].append(np.cumsum(counts, axis=1) / n_sims)
        out_rows.append(test[["GAME_ID", "PLAYER_ID", "PLAYER_NAME", "GAME_DATE", "SEASON", "MIN", "F_MIN_EW15"] + STATS])
        print(f"{m}: {len(test):,} player-games")
    rows = pd.concat(out_rows, ignore_index=True)
    cdfs = {s: np.vstack(out_cdf[s]) for s in STATS}
    np.savez_compressed(ROOT / "data" / "model_cdfs.npz", **cdfs)
    rows.to_parquet(ROOT / "data" / "model_rows.parquet", index=False)
    return rows, cdfs


def p_over(cdf_row, line):
    """P(over) conditional on no push."""
    fl = int(np.floor(line))
    if fl >= KMAX - 1:
        return 0.0
    p_le = cdf_row[fl]
    if float(line).is_integer():
        p_eq = cdf_row[fl] - (cdf_row[fl - 1] if fl > 0 else 0.0)
        return (1 - p_le) / max(1 - p_eq, 1e-9)
    return 1 - p_le


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def brier(p, y): return float(np.mean((p - y) ** 2))
def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return np.percentile(means, [5, 95])


def run(reuse=False):
    if reuse and (ROOT / "data" / "model_cdfs.npz").exists():
        rows = pd.read_parquet(ROOT / "data" / "model_rows.parquet")
        cdfs = dict(np.load(ROOT / "data" / "model_cdfs.npz"))
    else:
        rows, cdfs = model_cdfs()
    rows["ROW"] = np.arange(len(rows))
    idx = rows.set_index(["GAME_ID", "PLAYER_ID"]).ROW

    mkt = pd.read_parquet(ROOT / "data" / "odds" / "market.parquet")
    mkt = mkt[(mkt.snapshot == "close") & mkt.PLAYER_ID.notna()].copy()
    mkt["PLAYER_ID"] = mkt.PLAYER_ID.astype(int)
    mkt = mkt.join(idx, on=["GAME_ID", "PLAYER_ID"]).dropna(subset=["ROW"])
    mkt["ROW"] = mkt.ROW.astype(int)
    mkt = mkt.merge(rows[["ROW", "SEASON", "F_MIN_EW15"] + STATS], on="ROW")
    mkt["actual"] = [r[s] for r, s in zip(mkt[STATS].to_dict("records"), mkt.STAT)]
    mkt = mkt[mkt.actual != mkt.mkt_line].copy()  # drop pushes
    mkt["y"] = (mkt.actual > mkt.mkt_line).astype(float)
    mkt["model_p"] = [p_over(cdfs[s][r], L) for s, r, L in zip(mkt.STAT, mkt.ROW, mkt.mkt_line)]

    lines = ["# Model vs. the closing market", "",
             f"{len(mkt):,} props with a closing consensus line, {mkt.GAME_DATE.min():%Y-%m-%d} to {mkt.GAME_DATE.max():%Y-%m-%d}. "
             "Market = average de-vigged P(over) across books at the most common line.", "",
             "## 1. Accuracy at the closing line", "",
             "| Stat | Props | Brier market | Brier model | Log loss market | Log loss model | Over rate | Market mean P(over) | Model mean P(over) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for s in STATS + ["ALL"]:
        d = mkt if s == "ALL" else mkt[mkt.STAT == s]
        lines.append(f"| {s} | {len(d):,} | {brier(d.mkt_p_over, d.y):.4f} | {brier(d.model_p, d.y):.4f} | "
                     f"{logloss(d.mkt_p_over, d.y):.4f} | {logloss(d.model_p, d.y):.4f} | {d.y.mean():.3f} | "
                     f"{d.mkt_p_over.mean():.3f} | {d.model_p.mean():.3f} |")

    # 2. information test: train on earlier season(s), test on the latest full season + current
    seasons = sorted(mkt.SEASON.unique())
    lines += ["", "## 2. Does the model add information beyond the market?", "",
              "Logistic regression: outcome ~ logit(market) + logit(model). Fit on earlier seasons, scored on the next. "
              "A positive model weight that also improves out-of-sample log loss means the model knows something the closing line did not.", "",
              "| Test season | Weight market | Weight model | Log loss market only | Log loss blend |", "|---|---|---|---|---|"]
    for i in range(1, len(seasons)):
        tr, te = mkt[mkt.SEASON.isin(seasons[:i])], mkt[mkt.SEASON == seasons[i]]
        X = lambda d: np.c_[logit(d.mkt_p_over), logit(d.model_p)]
        lr = LogisticRegression(C=1e3).fit(X(tr), tr.y)
        blend = lr.predict_proba(X(te))[:, 1]
        lines.append(f"| {seasons[i]} | {lr.coef_[0][0]:.2f} | {lr.coef_[0][1]:.2f} | "
                     f"{logloss(te.mkt_p_over, te.y):.4f} | {logloss(blend, te.y):.4f} |")

    # 3. paper betting at the best available price among books posting the consensus line
    off = pd.read_parquet(ROOT / "data" / "odds" / "offers.parquet")
    off = off[(off.snapshot == "close") & off.PLAYER_ID.notna()].drop(columns=["mkt_line"], errors="ignore")
    off = off.merge(mkt[["event_id", "STAT", "NAME", "mkt_line", "model_p", "y", "SEASON", "F_MIN_EW15"]],
                    on=["event_id", "STAT", "NAME"])
    off = off[off.line == off.mkt_line]
    best = off.groupby(["event_id", "STAT", "NAME"]).agg(
        over=("over_price", "max"), under=("under_price", "max"), model_p=("model_p", "first"),
        y=("y", "first"), SEASON=("SEASON", "first"), STAT_=("STAT", "first"), mins=("F_MIN_EW15", "first")).reset_index()
    ev_o = best.model_p * decimal(best.over) - 1
    ev_u = (1 - best.model_p) * decimal(best.under) - 1
    best["side"] = np.where(ev_o >= ev_u, "over", "under")
    best["ev"] = np.maximum(ev_o, ev_u)
    best["profit"] = np.where(best.side == "over",
                              np.where(best.y == 1, decimal(best.over) - 1, -1.0),
                              np.where(best.y == 0, decimal(best.under) - 1, -1.0))
    lines += ["", "## 3. Paper bets at the best closing price (1 unit each, no real money)", "",
              "| Min model edge | Bets | Win rate | ROI | 90% CI on ROI | Overs share |", "|---|---|---|---|---|---|"]
    for th in [0.0, 0.03, 0.05, 0.08, 0.12]:
        b = best[best.ev >= th]
        if len(b) < 50:
            continue
        lo, hi = boot_ci(b.profit.to_numpy())
        win = (b.profit > 0).mean()
        lines.append(f"| {th:.0%} | {len(b):,} | {win:.1%} | {b.profit.mean():+.1%} | [{lo:+.1%}, {hi:+.1%}] | {(b.side == 'over').mean():.0%} |")
    lines += ["", "Same, edge at least 5%, split by stat and role (role player = under 26 projected minutes):", "",
              "| Segment | Bets | ROI | 90% CI |", "|---|---|---|---|"]
    b5 = best[best.ev >= 0.05].copy()
    b5["role"] = np.where(b5.mins < 26, "role player", "starter")
    for seg, g in list(b5.groupby("STAT_")) + list(b5.groupby("role")):
        if len(g) >= 50:
            lo, hi = boot_ci(g.profit.to_numpy())
            lines.append(f"| {seg} | {len(g):,} | {g.profit.mean():+.1%} | [{lo:+.1%}, {hi:+.1%}] |")

    # calibration plot vs market
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, s in zip(axes, STATS):
        d = mkt[mkt.STAT == s]
        for col, label, color in [("mkt_p_over", "market (de-vigged)", "#4a5568"), ("model_p", "model", "#2b6cb0")]:
            q = pd.qcut(d[col], 10, duplicates="drop")
            g = d.groupby(q, observed=True).agg(p=(col, "mean"), y=("y", "mean"))
            ax.plot(g.p, g.y, "o-", label=label, color=color)
        ax.plot([0, 1], [0, 1], "--", color="#999", lw=1)
        ax.set_title(f"{s}: predicted vs actual over rate"); ax.set_xlabel("predicted P(over)"); ax.set_ylabel("actual")
        ax.legend()
    fig.tight_layout(); fig.savefig(ROOT / "reports" / "market_calibration.png", dpi=130)

    (ROOT / "reports" / "market_summary.md").write_text("\n".join(lines) + "\n")
    mkt.to_parquet(ROOT / "data" / "market_eval.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    run(reuse="--reuse" in sys.argv)
