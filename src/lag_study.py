"""Analyze the line logger's data: do pick'em apps lag the sharp books, and do stale picks win?

Implements the tests written down in docs/lag_study_plan.md before any data existed.
  H1  lag:   after a sharp book consensus moves 1+, how long until the app follows
  H2  edge:  picks where the sharp fair probability at the app's line is >= 55%
  H3  model: hit rate when the model agrees vs disagrees (exploratory)
  Combo arm: PRA/PR/PA/RA lines under the v2 rules with rule 2c (pre-registered 2026-12-05).
  v3: v2 rules (2c for combos), overs only, counted from 2026-12-07 (pre-registered 2026-12-06).
  H1, v1 and v2 use the single stats only, as they were registered.

Writes data/lines/lag_report.md (kept local: it's built from odds data).

Usage:  python src/lag_study.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from line_logger import APPS, ET, OUT, SHARP, SINGLE_STATS  # noqa: E402
from market import implied, norm, power_devig  # noqa: E402
from model import COMBOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
THRESH = 0.55
BREAKEVENS = {"Underdog 3-pick 6.5x": 0.536, "6-pick power": 0.547, "2-pick 3x": 0.577}
STALE_AT = [2, 5, 15, 30]


def load():
    ch = [pd.read_parquet(f) for f in sorted(OUT.glob("changes_*.parquet"))]
    po = [pd.read_parquet(f) for f in sorted(OUT.glob("polls_*.parquet"))]
    if not ch:
        sys.exit("No line data yet. Run src/line_logger.py (or lines_vault.py pull) first.")
    ch, po = pd.concat(ch, ignore_index=True), pd.concat(po, ignore_index=True)
    ch["commence"] = pd.to_datetime(ch.commence, utc=True)
    ch["day"] = ch.commence.dt.tz_convert(ET).dt.strftime("%Y-%m-%d")
    po = po[po.ok]
    return ch, po


def states_at_polls(ch, po):
    """Every prop's state (line, over, under) at every successful poll of its event."""
    out = []
    for eid, polls in po.groupby("event_id"):
        c = ch[ch.event_id == eid].sort_values("polled_at")
        if c.empty:
            continue
        meta = c.iloc[0][["commence", "day", "home", "away"]]
        for t in sorted(polls.polled_at.unique()):
            snap = c[c.polled_at <= t].groupby(["book", "stat", "player"]).tail(1)
            snap = snap[snap.line.notna()].assign(t=t)
            out.append(snap)
        _ = meta
    s = pd.concat(out, ignore_index=True)
    reason = po.set_index(["event_id", "polled_at"]).reason
    s["reason"] = [reason.get((e, t), "base") for e, t in zip(s.event_id, s.t)]
    return s


def sharp_table(s):
    """Fair P(over) at each sharp book's own line, plus the consensus (median) sharp line."""
    sh = s[s.book.isin(SHARP) & s.over.notna() & s.under.notna()].copy()
    sh["p"] = power_devig(implied(sh.over), implied(sh.under))
    cons = sh.groupby(["event_id", "t", "stat", "player"]).line.median().rename("cons")
    return sh, cons


# ---------------------------------------------------------------- H1: lag
def lag_events(s, cons):
    c = cons.reset_index().sort_values("t")
    apps = s[s.book.isin(APPS)].set_index(["event_id", "stat", "player", "book"]).sort_index()
    rows = []
    for (eid, stat, pl), g in c.groupby(["event_id", "stat", "player"]):
        g = g.reset_index(drop=True)
        for i in range(1, len(g)):
            old, new, t0 = g.cons[i - 1], g.cons[i], g.t[i]
            move = new - old
            if abs(move) < 1:
                continue
            tip = s.loc[s.event_id == eid, "commence"].iloc[0]
            for app in APPS:
                k = (eid, stat, pl, app)
                if k not in apps.index:
                    continue
                a = apps.loc[[k]].sort_values("t")
                before = a[a.t < t0]
                if before.empty:
                    continue
                L0 = before.line.iloc[-1]
                if abs(L0 - new) <= abs(L0 - old) - 0.01:  # app was already closer to the new number
                    continue
                after = a[a.t >= t0]
                # the app "follows" once its line moved toward the new number by half the move, or it's pulled
                followed = after[(np.sign(move) * (after.line - L0) >= abs(move) / 2)]
                gone_t = None
                last_seen = a.t.max()
                polls_after = s[(s.event_id == eid) & (s.t > last_seen)].t
                if len(polls_after):
                    gone_t = polls_after.min()  # prop disappeared from the app
                    if gone_t <= t0:
                        continue  # already pulled before the sharp move: nothing to lag
                cand = [x for x in [followed.t.min() if len(followed) else None, gone_t] if x is not None]
                if cand:
                    lag, done = (min(cand) - t0).total_seconds() / 60, True
                else:  # censored: still stale at tip, or at the last poll so far
                    end = min(tip, s.loc[s.event_id == eid, "t"].max())
                    lag, done = (end - t0).total_seconds() / 60, False
                rows.append(dict(event_id=eid, stat=stat, player=pl, app=app, t0=t0, move=move, app_line=L0,
                                 lag_min=lag, followed=done, mins_to_tip=(tip - t0).total_seconds() / 60))
    return pd.DataFrame(rows)


def stale_share(lags, m):
    """Share still stale after m minutes, among moves we watched for at least m minutes."""
    ok = lags[(lags.followed) | (lags.lag_min >= m)]
    return (ok.lag_min >= m).mean() if len(ok) else np.nan, len(ok)


# ---------------------------------------------------------------- H2: stale picks
def model_pmfs():
    out = {}
    for f in (ROOT / "data" / "dists").glob("*.parquet"):
        d = pd.read_parquet(f)
        for r in d.itertuples(index=False):
            out[(f.stem, norm(r.PLAYER), r.STAT)] = np.asarray(r.pmf)
    return out


def p_over_pmf(pmf, line):
    over = pmf[int(np.floor(line)) + 1:].sum()
    if float(line).is_integer():
        push = pmf[int(line)] if int(line) < len(pmf) else 0
        return over / max(1 - push, 1e-9)
    return over


def fair_at(line, sharp_rows, pmf):
    """Sharp fair P(over) at the app's line: exact-line books if any, else shift the nearest by the model."""
    same = sharp_rows[sharp_rows.line == line]
    if len(same):
        return same.p.mean(), "exact", 0.0
    if pmf is None or sharp_rows.empty:
        return np.nan, None, np.nan
    pin = sharp_rows[sharp_rows.book == "pinnacle"]
    ref = pin if len(pin) else sharp_rows
    ref = ref.iloc[(ref.line - line).abs().argsort()[:1]]
    Ls, ps = ref.line.iloc[0], ref.p.iloc[0]
    return float(np.clip(ps + p_over_pmf(pmf, line) - p_over_pmf(pmf, Ls), 0.01, 0.99)), "shifted", abs(line - Ls)


def picks(s, sh, pmfs, ctx=None, sides=("over", "under")):
    """v1 picks, or v2 picks when `ctx` (pick_rules.Context) is given: same threshold, plus the v2 rules.
    sides=("over",) is the v3 overs-only arm. One pick per player, stat and day: the first that qualifies,
    on either app (the same prop on both apps, or both sides at different lines, isn't a second pick)."""
    import pick_rules as R
    sh_idx = sh.set_index(["event_id", "t", "stat", "player"]).sort_index()
    app = s[s.book.isin(APPS)].sort_values("t")
    rows, taken, per_game = [], set(), {}
    for r in app.itertuples(index=False):
        k = (r.event_id, r.t, r.stat, r.player)
        if k not in sh_idx.index:
            continue
        pmf = pmfs.get((r.day, r.player, r.stat))
        sharp = sh_idx.loc[[k]]
        p, how, shift = fair_at(r.line, sharp, pmf)
        if np.isnan(p):
            continue
        side = "over" if p >= THRESH else "under" if p <= 1 - THRESH else None
        if side not in sides or (r.day, r.player, r.stat) in taken:
            continue
        if ctx is not None:
            if per_game.get(r.event_id, 0) >= R.PER_GAME:
                continue
            if R.check(ctx, r.player, r.day, r.t, r.event_id, side, how, shift, sharp.book.unique(),
                       combo=r.stat in COMBOS):
                continue  # fails now; may still qualify at a later poll
            per_game[r.event_id] = per_game.get(r.event_id, 0) + 1
        taken.add((r.day, r.player, r.stat))
        mp = p_over_pmf(pmf, r.line) if pmf is not None else np.nan
        rows.append(dict(day=r.day, event_id=r.event_id, t=r.t, commence=r.commence, app=r.book, stat=r.stat,
                         player=r.player, line=r.line, side=side, p_side=p if side == "over" else 1 - p, how=how,
                         reason=r.reason, mins_to_tip=(r.commence - r.t).total_seconds() / 60,
                         model_p_side=(mp if side == "over" else 1 - mp) if pmf is not None else np.nan))
    return pd.DataFrame(rows)


def grade(pk, s, sh, pmfs):
    logs = pd.concat([pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("player_logs_*.parquet")])
    logs["day"] = pd.to_datetime(logs.GAME_DATE).dt.strftime("%Y-%m-%d")
    logs["player"] = logs.PLAYER_NAME.map(norm)
    for c, parts in COMBOS.items():
        logs[c] = logs[list(parts)].sum(axis=1)
    box = logs.drop_duplicates(["day", "player"]).set_index(["day", "player"])
    res, final_line, close_p = [], [], []
    last = s.sort_values("t").groupby(["event_id", "book", "stat", "player"]).tail(1).set_index(
        ["event_id", "book", "stat", "player"])
    sh_last = sh.sort_values("t")
    for r in pk.itertuples(index=False):
        b = box.loc[(r.day, r.player)] if (r.day, r.player) in box.index else None
        if b is None or b.MIN == 0:
            res.append(np.nan)
        else:
            x = b[r.stat]
            res.append(np.nan if x == r.line else float((x > r.line) == (r.side == "over")))
        lk = (r.event_id, r.app, r.stat, r.player)
        final_line.append(last.line.get(lk, np.nan))
        g = sh_last[(sh_last.event_id == r.event_id) & (sh_last.stat == r.stat) & (sh_last.player == r.player)]
        if len(g):
            g = g[g.t == g.t.max()]
            p, _, _ = fair_at(r.line, g, pmfs.get((r.day, r.player, r.stat)))
            close_p.append(p if r.side == "over" else 1 - p)
        else:
            close_p.append(np.nan)
    pk = pk.assign(hit=res, final_line=final_line, close_p_side=close_p)
    pk["line_clv"] = np.where(pk.side == "over", pk.final_line - pk.line, pk.line - pk.final_line)
    return pk


def boot_ci(pk, n=2000, seed=0):
    g = pk.dropna(subset=["hit"]).groupby("event_id").hit.agg(["sum", "count"])
    if len(g) < 5:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (n, len(g)))
    rates = g["sum"].values[idx].sum(1) / g["count"].values[idx].sum(1)
    return np.quantile(rates, 0.05), np.quantile(rates, 0.95)


def summary_rows(d):
    d = d.dropna(subset=["hit"])
    if d.empty:
        return dict(n=0)
    return dict(n=len(d), hit=d.hit.mean(), avg_p=d.p_side.mean(), line_clv=d.line_clv.mean(),
                close_p=d.close_p_side.mean())


V2_START = "2026-12-04"
V3_START = "2026-12-07"   # v3 (overs only) was pre-registered on 2026-12-06


def h2_section(pk, title, short=False):
    L = [title + "\n"]
    if pk.empty:
        return L + ["No picks yet.\n"]
    g = pk.dropna(subset=["hit"])
    L.append(f"{len(pk)} flagged picks, {len(g)} graded so far.\n")
    if not len(g):
        return L
    lo, hi = boot_ci(pk)
    L.append(f"Hit rate **{g.hit.mean():.1%}** (90% game-clustered bootstrap {lo:.1%} to {hi:.1%}); "
             f"average sharp fair probability at pick time {g.p_side.mean():.1%}. "
             f"App line moved our way {(g.line_clv > 0).mean():.0%}, against {(g.line_clv < 0).mean():.0%}.\n")
    for name, be in BREAKEVENS.items():
        bt = binomtest(int(g.hit.sum()), len(g), be, alternative="greater")
        L.append(f"- vs {name} ({be:.1%}): one-sided p = {bt.pvalue:.3f}")
    if short:
        return L + [""]
    L.append("\n| Split | group | n | hit | avg fair p | line CLV |\n|---|---|---|---|---|---|")
    pk = pk.assign(window=pd.cut(pk.mins_to_tip, [0, 30, 90, 1e9], labels=["<30m", "30-90m", "90m+"]))
    for col in ["app", "stat", "side", "reason", "how", "window"]:
        for k, d in pk.groupby(col, observed=True):
            r = summary_rows(d)
            if r["n"]:
                L.append(f"| {col} | {k} | {r['n']} | {r['hit']:.1%} | {r['avg_p']:.1%} | {r['line_clv']:+.2f} |")
    m = g.dropna(subset=["model_p_side"])
    if len(m):
        L.append("\nExploratory (H3), does the model add anything?")
        for lab, d in [("model agrees (>50%)", m[m.model_p_side > 0.5]), ("model disagrees", m[m.model_p_side <= 0.5])]:
            if len(d):
                L.append(f"- {lab}: {len(d)} picks, hit {d.hit.mean():.1%}")
    L.append(f"\nProgress toward the 3,000-pick decision: {len(g):,} graded.\n")
    return L


def main():
    ch, po = load()
    s_all = states_at_polls(ch, po)
    s, s_combo = s_all[s_all.stat.isin(SINGLE_STATS)], s_all[~s_all.stat.isin(SINGLE_STATS)]
    sh, cons = sharp_table(s)
    lags = lag_events(s, cons)
    pmfs = model_pmfs()
    pk = picks(s, sh, pmfs)
    pk = grade(pk, s, sh, pmfs) if len(pk) else pk
    import pick_rules as R
    ctx = R.Context()
    pk2 = picks(s, sh, pmfs, ctx=ctx)
    pk2 = grade(pk2, s, sh, pmfs) if len(pk2) else pk2
    sh_c, _ = sharp_table(s_combo) if len(s_combo) else (s_combo, None)
    pkc = picks(s_combo, sh_c, pmfs, ctx=ctx) if len(sh_c) else pd.DataFrame()
    pkc = grade(pkc, s_combo, sh_c, pmfs) if len(pkc) else pkc
    sh_all, _ = sharp_table(s_all)
    pk3 = picks(s_all, sh_all, pmfs, ctx=ctx, sides=("over",))
    pk3 = grade(pk3, s_all, sh_all, pmfs) if len(pk3) else pk3
    days = sorted(ch.day.unique())
    L = [f"# Pick'em line-lag study: results so far\n",
         f"Data: {len(days)} day(s) ({days[0]} to {days[-1]}), {po.event_id.nunique()} games, {len(po):,} polls "
         f"({(po.reason != 'base').mean():.0%} of them bursts), {int(po.credits.sum()):,} credits.\n",
         "Plan and stop rules: docs/lag_study_plan.md\n", "## H1: do the apps lag the sharp books?\n"]
    if lags.empty:
        L.append("No sharp moves of 1+ with an app line to compare yet.\n")
    else:
        L.append(f"{len(lags)} app-lines caught on the wrong side of a sharp move "
                 f"({lags.followed.sum()} later followed, {(~lags.followed).sum()} not yet when last seen).\n")
        L.append("| App | moves | median lag (min, followed only) | " + " | ".join(f"stale at {m}m" for m in STALE_AT) + " |")
        L.append("|---|---|---|" + "---|" * len(STALE_AT))
        for app, g in [("all", lags)] + list(lags.groupby("app")):
            cells = []
            for m in STALE_AT:
                sh_, n_ = stale_share(g, m)
                cells.append(f"{sh_:.0%} (n={n_})" if n_ else "–")
            med = g[g.followed].lag_min.median()
            L.append(f"| {app} | {len(g)} | {med:.1f} | " + " | ".join(cells) + " |")
        s5, n5 = stale_share(lags, 5)
        verdict = ("meets" if (n5 >= 100 and s5 >= 0.25) else "doesn't meet yet")
        L.append(f"\nPre-registered bar (>=25% still stale at 5 min over >=100 moves): **{verdict}** "
                 f"({s5:.0%} over {n5}).\n")
    L += h2_section(pk, "## H2: do stale picks clear the break-even? (v1)")
    L += h2_section(pk2, "## v2: same picks with game context (docs/lag_study_plan.md, v2 rules)")
    new = pk2[pk2.day >= V2_START] if len(pk2) else pk2
    L += h2_section(new, f"### v2 since launch ({V2_START}): the real test", short=True)
    L += h2_section(pk3[pk3.day >= V3_START] if len(pk3) else pk3,
                    f"## v3: overs only, since {V3_START} (docs/lag_study_plan.md, v3)")
    L += h2_section(pk3, "### v3 rules replayed on earlier days (not evidence: the rule came from these days)",
                    short=True)
    L += h2_section(pkc, "## Combo arm: PRA, P+R, P+A, R+A (docs/lag_study_plan.md, combo arm)")
    if len(pkc) and pkc.hit.notna().any():
        g = pkc.dropna(subset=["hit", "close_p_side"])
        L.append(f"Primary metric, average sharp closing fair probability of the picked side: "
                 f"**{g.close_p_side.mean():.1%}** over {len(g)} graded picks (verdict at 300).\n")
    out = OUT / "lag_report.md"
    out.write_text("\n".join(L) + "\n")
    pk.to_parquet(OUT / "picks.parquet", index=False) if len(pk) else None
    pk2.to_parquet(OUT / "picks_v2.parquet", index=False) if len(pk2) else None
    pkc.to_parquet(OUT / "picks_combo.parquet", index=False) if len(pkc) else None
    pk3.to_parquet(OUT / "picks_v3.parquet", index=False) if len(pk3) else None
    lags.to_parquet(OUT / "lags.parquet", index=False) if len(lags) else None
    print("\n".join(L))
    print(f"\nsaved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
