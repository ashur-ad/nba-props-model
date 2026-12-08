"""Tonight's pick'em board: every pick'em app line (PrizePicks, Underdog, Pick6, Dabble, ParlayPlay) priced by the sharp books and the model.

For each app line on a game that hasn't started:
  sharp_p   fair chance from the sharp books (power devig), at the app's exact line when a
            sharp book posts it, otherwise shifted to the app's line with the model's distribution
  model_p   the model's own chance (points/rebounds/assists and their combos; not threes)
  combo_p   the two blended in log-odds with the weight the backtest found (7% model), the v1 number
  why       reasons the line fails the v2 rules (src/pick_rules.py); empty means it passes.
            v2 uses sharp_p alone and keeps at most 2 picks per game. Combo lines (PRA, PR, PA, RA)
            follow the combo arm's rules and get their own 2 per game.
  move      "old → new" when the sharp consensus line moved in the last MOVE_WINDOW_MIN minutes toward
            this side and the app is still on the old number (a real lag); empty for ordinary lines.
Then it builds the best entry for a chosen payout: the top picks from different games.

Used by the dashboard (app.py). Data comes from src/line_logger.py, either running on this
Mac or pulled from the cloud's encrypted lines-data branch.
"""
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lag_study import fair_at, model_pmfs, p_over_pmf  # noqa: E402
from line_logger import BOARD_APPS, ET, OUT, SHARP  # noqa: E402
from model import COMBOS  # noqa: E402
from market import implied, power_devig  # noqa: E402
import pick_rules as R  # noqa: E402

MODEL_W = 0.07   # blend weight on the model, from the market backtest (reports/market_summary.md)
# Apps with one payout for every pick: the feed shows a placeholder price (-137), so beating the entry's
# break-even is the edge. Dabble and ParlayPlay instead price each pick, so a pick only has an edge when
# the sharp books' chance beats the app's own price (app_p, which includes its cut).
FLAT_APPS = {"prizepicks", "underdog", "pick6"}
# A "sharp move": the sharp books' consensus line changed within this many minutes and the app line is still
# on the old side. Apps follow in a median 3 minutes (lag report), so older gaps aren't lag any more.
MOVE_WINDOW_MIN = 20
APP_NAME = {"prizepicks": "PrizePicks", "underdog": "Underdog", "pick6": "DraftKings Pick6",
            "dabble_us_dfs": "Dabble", "parlayplay": "ParlayPlay"}
STAT_WORD = {"PTS": "points", "REB": "rebounds", "AST": "assists", "FG3M": "threes",
             "PRA": "pts+reb+ast", "PR": "pts+reb", "PA": "pts+ast", "RA": "reb+ast"}
# all-or-nothing payouts. Underdog's come from its help center snippets (unconfirmed, check the app);
# PrizePicks' Power payouts are from its Sept 2026 article, but real-money PrizePicks may be peer-to-peer.
ENTRIES = {
    "Underdog 2-pick (3.5x)": ("underdog", 2, 3.5),
    "Underdog 3-pick (6.5x)": ("underdog", 3, 6.5),
    "PrizePicks 2-pick Power (3x)": ("prizepicks", 2, 3.0),
    "PrizePicks 3-pick Power (6x)": ("prizepicks", 3, 6.0),
    "PrizePicks 4-pick Power (10x)": ("prizepicks", 4, 10.0),
    "PrizePicks 6-pick Power (37.5x)": ("prizepicks", 6, 37.5),
}


def breakeven(n, mult):
    return mult ** (-1 / n)


def refresh(max_age_min=5):
    """Pull the cloud logger's data if nothing local has been written lately. Returns a note."""
    files = sorted(OUT.glob("changes_*.parquet"))
    age = (time.time() - files[-1].stat().st_mtime) / 60 if files else 1e9
    if age <= max_age_min:
        return "live on this Mac"
    try:
        import lines_vault
        lines_vault.pull()
        return "pulled from the cloud logger"
    except Exception as exc:  # offline, branch not there yet, no key
        return f"couldn't pull cloud data ({type(exc).__name__})"


def _changes():
    files = sorted(OUT.glob("changes_*.parquet"))[-2:]
    if not files:
        return pd.DataFrame()
    ch = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    ch["commence"] = pd.to_datetime(ch.commence, utc=True)
    ch["polled_at"] = pd.to_datetime(ch.polled_at, utc=True)
    return ch[ch.commence > datetime.now(timezone.utc)]


def latest_state(ch=None):
    """Last known line per (game, book, stat, player) for games that haven't started."""
    ch = _changes() if ch is None else ch
    if ch.empty:
        return ch, None
    last = ch.sort_values("polled_at").groupby(["event_id", "book", "stat", "player"]).tail(1)
    last = last[last.line.notna()].copy()
    last["day"] = last.commence.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    return last, ch.polled_at.max()


def sharp_moves(ch, now, window_min=MOVE_WINDOW_MIN):
    """Props whose sharp consensus line (median over the sharp books) changed in the last window_min minutes.
    Returns {(event_id, stat, player): (old_line, new_line, moved_at)}."""
    sh = ch[ch.book.isin(SHARP)].sort_values("polled_at")
    if sh.empty:
        return {}
    keys = ["event_id", "book", "stat", "player"]
    cut = now - pd.Timedelta(minutes=window_min)

    def cons(rows):
        last = rows.groupby(keys).tail(1)
        return last[last.line.notna()].groupby(["event_id", "stat", "player"]).line.median()

    then, nw = cons(sh[sh.polled_at <= cut]), cons(sh)
    both = pd.concat([then.rename("old"), nw.rename("new")], axis=1).dropna()
    both = both[both.old != both.new]
    recent = sh[sh.polled_at > cut].groupby(["event_id", "stat", "player"]).polled_at.max()
    return {k: (r.old, r.new, recent.get(k, now)) for k, r in both.iterrows()}


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def board(ctx=None):
    """ctx: a pick_rules.Context (slow to build, so callers can reuse one)."""
    ctx = ctx or R.Context()
    now = datetime.now(timezone.utc)
    ch = _changes()
    last, updated = latest_state(ch)
    if last.empty:
        return pd.DataFrame(), updated
    sh = last[last.book.isin(SHARP) & last.over.notna() & last.under.notna()].copy()
    sh["p"] = power_devig(implied(sh.over), implied(sh.under))
    sh_idx = sh.set_index(["event_id", "stat", "player"]).sort_index()
    pmfs = model_pmfs()
    moves = sharp_moves(ch, pd.Timestamp(now))
    rows = []
    for r in last[last.book.isin(BOARD_APPS)].itertuples(index=False):
        k = (r.event_id, r.stat, r.player)
        if k not in sh_idx.index:
            continue
        sharp = sh_idx.loc[[k]]
        pmf = pmfs.get((r.day, r.player, r.stat))
        p, how, shift = fair_at(r.line, sharp, pmf)
        if np.isnan(p):
            continue
        mp = p_over_pmf(pmf, r.line) if pmf is not None else np.nan
        combo = p if np.isnan(mp) else 1 / (1 + np.exp(-((1 - MODEL_W) * _logit(p) + MODEL_W * _logit(mp))))
        side = "over" if p >= 0.5 else "under"   # v2: the sharp books pick the side
        why = R.check(ctx, r.player, r.day, now, r.event_id, side, how, shift, sharp.book.unique(),
                      combo=r.stat in COMBOS)
        flip = (lambda x: x) if side == "over" else (lambda x: 1 - x)
        app_p = np.nan
        if r.book not in FLAT_APPS:
            price = r.over if side == "over" else r.under
            app_p = float(implied(price)) if not pd.isna(price) else np.nan
            if np.isnan(app_p):
                why.append("the app shows no price for this side")
            elif flip(p) <= app_p:
                why.append(f"the app's price ({app_p:.0%}) already covers it")
        mv = moves.get(k)
        # the app is still on the old number, and the move points at our side
        lagging = mv is not None and ((mv[1] > mv[0] and side == "over" and r.line <= mv[0]) or
                                      (mv[1] < mv[0] and side == "under" and r.line >= mv[0]))
        move = f"{mv[0]:g} → {mv[1]:g}" if lagging else ""
        rows.append(dict(app=r.book, move=move, moved_at=mv[2] if lagging else pd.NaT, app_p=app_p, event_id=r.event_id, game=f"{r.away} @ {r.home}", tip=r.commence,
                         player=r.player.title(), stat=r.stat, line=r.line, side=side,
                         sharp_p=flip(p), model_p=flip(mp) if not np.isnan(mp) else np.nan, combo_p=flip(combo),
                         how=how, shift=shift, books=int(sharp.book.nunique()), why="; ".join(why),
                         sharp_lines=", ".join(f"{b}: {l:g}" for b, l in zip(sharp.book, sharp.line)),
                         polled_at=r.polled_at))
    b = pd.DataFrame(rows)
    if len(b):
        b = b.sort_values("sharp_p", ascending=False).reset_index(drop=True)
    return b, updated


def v2(b):
    """Lines that pass the v2 rules (combo arm rules for combos), best 2 per game in each arm.
    One line per player and stat: the best-priced, so the board never takes both sides or the same prop twice."""
    ok = b[b.why == ""].drop_duplicates(["event_id", "player", "stat"])
    return ok.groupby([ok.event_id, ok.stat.isin(COMBOS)], sort=False).head(R.PER_GAME)


def v3(b):
    """The overs-only test (pre-registered 2026-12-06): v2's rules, overs only, best 2 per game."""
    ok = b[(b.why == "") & (b.side == "over")].drop_duplicates(["event_id", "player", "stat"])
    return ok.groupby("event_id", sort=False).head(R.PER_GAME)


def best_entry(b, entry, col="sharp_p"):
    """Top picks for one entry type: the app's best legs, one per game so they don't move together.
    col is the probability to rank and price by: sharp_p for v2, combo_p for v1."""
    app, n, mult = ENTRIES[entry]
    cand = b[(b.app == app) & (b[col] >= breakeven(n, mult))].sort_values(col, ascending=False)
    legs = cand.drop_duplicates("event_id").drop_duplicates("player").head(n)
    if len(legs) < n:
        return legs, np.nan, np.nan
    p_all = float(np.prod(legs[col]))
    return legs, p_all, p_all * mult - 1
