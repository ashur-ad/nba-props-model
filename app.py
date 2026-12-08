"""Local dashboard for the props model.

Start it with:  .venv/bin/streamlit run app.py
"""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
ET = ZoneInfo("America/New_York")
LOG = ROOT / "forecasts" / "forecast_log.csv"
SETTLED = ROOT / "forecasts" / "settled.csv"
STATUS = ROOT / "data" / "status.json"
AUTO_LOG = ROOT / "data" / "auto.log"
PY = str(ROOT / ".venv" / "bin" / "python")
STAT_NAME = {"PTS": "Points", "REB": "Rebounds", "AST": "Assists"}
PT = ZoneInfo("America/Los_Angeles")

st.set_page_config(page_title="Props desk", page_icon="🏀", layout="wide")

# Public demo mode: no local forecast log (e.g. Streamlit Cloud) or NBA_PROPS_DEMO=1
import os  # noqa: E402
if os.environ.get("NBA_PROPS_DEMO") == "1" or not LOG.exists():
    import demo_page  # noqa: E402
    demo_page.render()
    st.stop()


def status():
    return json.loads(STATUS.read_text()) if STATUS.exists() else {}


def run_script(args, label):
    with st.spinner(label):
        r = subprocess.run([PY, *args], cwd=ROOT / "src", capture_output=True, text=True)
    if r.returncode != 0:
        st.error(f"{label} failed")
        st.code(r.stderr[-2000:])
    else:
        st.success(f"{label}: done")
        st.cache_data.clear()
    return r


def load_log():
    return _load_log(LOG.stat().st_mtime if LOG.exists() else 0)


@st.cache_data
def _load_log(_mtime):  # cache refreshes whenever the file changes
    if not LOG.exists():
        return pd.DataFrame()
    d = pd.read_csv(LOG, dtype={"GAME_ID": str})
    d["GAME_ID"] = d.GAME_ID.str.zfill(10)
    return d


def load_dists(day):
    p = ROOT / "data" / "dists" / f"{day}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


from html import escape  # noqa: E402

# Tokens: paper #F3F5F8 · panel #FFFFFF · rule #D6DDE6 · ink #142033 · muted #5B6B80 · maple #B8651B
#         over #1E7A4C · under #B23A2A. Display Barlow Condensed, body Public Sans, numbers IBM Plex Mono.
# Signature: the scoreboard plate, the only dark element on the page, for the one pick that matters most.
st.html("""<style>
:root{--ink:#142033;--muted:#5B6B80;--rule:#D6DDE6;--panel:#FFFFFF;--maple:#B8651B;--over:#1E7A4C;--under:#B23A2A;
--disp:'Barlow Condensed',sans-serif;--mono:'IBM Plex Mono',monospace}
h1,h2,h3,h4{letter-spacing:.01em}
h4{text-transform:uppercase;font-size:1.05rem!important;letter-spacing:.06em;color:var(--muted)}
.mast{display:flex;align-items:baseline;justify-content:space-between;flex-wrap:wrap;gap:.5rem 1.5rem;
  border-bottom:2px solid var(--ink);padding-bottom:.4rem;margin-bottom:.2rem}
.mast b{font-family:var(--disp);font-size:2.1rem;font-weight:700;text-transform:uppercase;letter-spacing:.02em;color:var(--ink)}
.mast b i{font-style:normal;color:var(--maple)}
.chips{display:flex;gap:.4rem;flex-wrap:wrap}
.chip{font-family:var(--mono);font-size:.74rem;color:var(--muted);border:1px solid var(--rule);border-radius:999px;
  padding:.1rem .6rem;background:var(--panel)}
.chip.live{color:var(--over);border-color:#BFDCCB}
.card{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:.8rem .95rem;margin-bottom:.75rem;
  border-left:4px solid var(--rule)}
.card.over{border-left-color:var(--over)} .card.under{border-left-color:var(--under)}
.card .who{font-weight:700;font-size:1rem;color:var(--ink)}
.card .meta{font-size:.78rem;color:var(--muted);margin-top:.05rem}
.card .pick{display:flex;align-items:baseline;gap:.55rem;margin:.55rem 0 .35rem}
.side{font-family:var(--disp);font-weight:700;font-size:.85rem;letter-spacing:.08em;padding:.05rem .45rem;border-radius:3px;color:#fff}
.side.over{background:var(--over)} .side.under{background:var(--under)}
.card .line{font-family:var(--disp);font-size:1.45rem;font-weight:600;color:var(--ink)}
.card .row{display:flex;justify-content:space-between;align-items:baseline;font-size:.82rem;color:var(--muted)}
.num{font-family:var(--mono);font-weight:500;color:var(--ink)}
.big{font-family:var(--mono);font-size:1.25rem;font-weight:500;color:var(--ink)}
.flag{display:inline-block;font-family:var(--mono);font-size:.72rem;color:var(--maple);border:1px solid #E7C9AC;
  background:#FBF3EA;border-radius:3px;padding:0 .4rem;margin-top:.4rem}
.plate{background:var(--ink);color:#E6EBF1;border-radius:8px;padding:1rem 1.25rem;display:grid;
  grid-template-columns:auto 1fr;gap:.2rem 1.4rem;align-items:center;margin:.3rem 0 .9rem;
  box-shadow:inset 0 0 0 1px #24324D}
.plate .pct{font-family:var(--disp);font-size:4.2rem;line-height:.9;font-weight:700;color:#F2B45C;
  font-variant-numeric:tabular-nums;grid-row:span 2;text-shadow:0 0 18px rgba(242,180,92,.25)}
.plate .pct small{display:block;font-family:var(--mono);font-size:.68rem;font-weight:400;color:#8FA0B8;
  letter-spacing:.06em;text-transform:uppercase;text-shadow:none;margin-top:.35rem}
.plate .what{font-family:var(--disp);font-size:1.75rem;line-height:1.1;font-weight:600;color:#fff;text-transform:uppercase;letter-spacing:.02em}
.plate .ctx{font-family:var(--mono);font-size:.78rem;color:#8FA0B8}
.plate .ctx em{font-style:normal;color:#F2B45C}
.tbl{width:100%;border-collapse:collapse;font-size:.86rem;background:var(--panel);border:1px solid var(--rule);border-radius:6px}
.tbl th{font-family:var(--disp);text-transform:uppercase;letter-spacing:.06em;font-weight:600;color:var(--muted);
  text-align:left;padding:.45rem .7rem;border-bottom:1px solid var(--rule);font-size:.82rem}
.tbl td{padding:.45rem .7rem;border-bottom:1px solid #EDF1F5;color:var(--ink)}
.tbl tr:last-child td{border-bottom:0}
.tbl td.r,.tbl th.r{text-align:right}
.tbl tr.done td{color:var(--muted)}
.bar{position:relative;height:6px;background:#EDF1F5;border-radius:3px;min-width:90px}
.bar span{position:absolute;inset:0 auto 0 0;background:var(--ink);border-radius:3px}
.bar i{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--maple)}
.note{font-size:.8rem;color:var(--muted);margin:.35rem 0 0}
@media (max-width:640px){.plate{grid-template-columns:1fr}.plate .pct{grid-row:auto;font-size:3.4rem}.mast b{font-size:1.7rem}}
</style>""")


def mast(chips):
    st.html('<div class="mast"><b>Props <i>desk</i></b><div class="chips">'
            + "".join(f'<span class="chip{" live" if live else ""}">{escape(t)}</span>' for t, live in chips)
            + "</div></div>")


def card(who, meta, side, line, rows, flag="", foot=""):
    """One prop as a card. side: 'over'/'under'; rows: [(label, value)] shown as label … value lines."""
    word = {"over": "MORE", "under": "LESS"}.get(side, side.upper())
    body = "".join(f'<div class="row"><span>{escape(a)}</span><span class="num">{escape(b)}</span></div>'
                   for a, b in rows)
    st.html(f'<div class="card {side}"><div class="who">{escape(who)}</div><div class="meta">{escape(meta)}</div>'
            f'<div class="pick"><span class="side {side}">{word}</span><span class="line">{escape(line)}</span></div>'
            f'{body}{f"<div class=meta>{escape(foot)}</div>" if foot else ""}'
            f'{f"<span class=flag>{escape(flag)}</span>" if flag else ""}</div>')


def wilson(k, n, z=1.645):
    """90% interval for a hit rate."""
    if not n:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def record_table(rows, need, first="Arm"):
    """rows: [(label, hits, graded)]. A bar per arm with the break-even marked."""
    out = []
    for label, k, n in rows:
        lo, hi = wilson(k, n)
        rate = k / n if n else np.nan
        bar = (f'<div class="bar"><span style="width:{rate:.0%}"></span><i style="left:{need:.1%}"></i></div>'
               if n else "")
        out.append(f"<tr><td>{escape(label)}</td><td class=r>{k} of {n}</td>"
                   f"<td class=r>{'–' if not n else f'{rate:.0%}'}</td>"
                   f"<td class=r>{'–' if not n else f'{lo:.0%}–{hi:.0%}'}</td><td>{bar}</td></tr>")
    st.html(f'<table class="tbl"><tr><th>{first}</th><th class=r>Hits</th><th class=r>Rate</th>'
            f'<th class=r>Likely range</th><th>vs {need:.1%} needed</th></tr>{"".join(out)}</table>')


@st.fragment(run_every="2m")
def _watch_for_new_forecasts():
    """Reload the page on its own when the background job writes new forecasts."""
    m = LOG.stat().st_mtime if LOG.exists() else 0
    if st.session_state.setdefault("_log_mtime", m) != m:
        st.session_state["_log_mtime"] = m
        st.rerun(scope="app")


_watch_for_new_forecasts()

s = status()
mast([(f"forecast {s.get('last_run_et', 'never')} ET", False),
      (f"{s.get('credits_remaining', '?')} odds credits", False),
      ("paper tracking only · not legal to play in CA", False)])

BOOKS = {"draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM", "williamhill_us": "Caesars",
         "betrivers": "BetRivers", "bovada": "Bovada", "betonlineag": "BetOnline", "espnbet": "ESPN BET",
         "fanatics": "Fanatics", "ballybet": "Bally Bet", "hardrockbet": "Hard Rock Bet", "fliff": "Fliff"}
WORD = {"PTS": "points", "REB": "rebounds", "AST": "assists"}


def payout(odds, stake=10):
    """What a $10 bet wins (profit) at American odds."""
    if pd.isna(odds):
        return None
    return stake * odds / 100 if odds > 0 else stake * 100 / -odds


def odds_text(odds, book):
    if pd.isna(odds):
        return "—"
    return f"**{int(odds):+d}** at {BOOKS.get(book, book)} (bet $10, win ${payout(odds):.2f})"


today = datetime.now(ET).strftime("%Y-%m-%d")
_log = load_log()
_day = _log[_log.generated_at_et.str.startswith(today)] if not _log.empty else _log
latest_today = (_day.sort_values("generated_at_et").drop_duplicates(["GAME_ID", "PLAYER", "STAT"], keep="last")
                if not _day.empty else _day)

tab_picks, tab_simple, tab_tonight, tab_record, tab_auto, tab_how = st.tabs(
    ["Best picks tonight", "Simple view", "Full table", "Track record", "Automation", "How to read this"])

# ------------------------------------------------------------------ pick'em board
import pickem_board as PB  # noqa: E402


@st.cache_resource(ttl=600)
def _rules_context():
    return PB.R.Context()


@st.cache_data(ttl=60)
def _board(_key):
    note = PB.refresh()
    b, updated = PB.board(_rules_context())
    return b, updated, note


@st.cache_data(ttl=600)
def _paper_record(name):
    f = ROOT / "data" / "lines" / name
    if not f.exists():
        return None
    p = pd.read_parquet(f)
    return p if "hit" in p else None


def _pct(x):
    return "–" if pd.isna(x) else f"{x:.0%}"


def board_card(r, col):
    src = "same line at the sharp books" if r.how == "exact" else f"shifted {r.shift:g} pt with the model"
    card(r.player, f"{r.game} · {r.tip_label} · {PB.APP_NAME[r.app]}", r.side,
         f"{r.line:g} {PB.STAT_WORD[r.stat]}",
         [("Chance it hits", f"{getattr(r, col):.0%}"),
          ("Sharp books · model", f"{_pct(r.sharp_p)} · {_pct(r.model_p)}")],
         foot=f"{r.books} sharp book{'s' if r.books != 1 else ''}, {src}", flag=f"sharp move {r.move}, app hasn't followed" if r.move else "")


def plate(r, col, app_name):
    move = (f"Sharp books moved <em>{escape(r.move)}</em> · {escape(app_name)} still at {r.line:g}" if r.move
            else f"No recent sharp move · the line just sits off the sharp books")
    st.html(f'<div class="plate"><div class="pct">{getattr(r, col):.0%}<small>chance it hits</small></div>'
            f'<div class="what">{escape(r.player)} · {"More" if r.side == "over" else "Less"} {r.line:g} '
            f'{escape(PB.STAT_WORD[r.stat])}</div>'
            f'<div class="ctx">{escape(app_name)} · {escape(r.game)} · {escape(r.tip_label)}<br>{move}</div></div>')


with tab_picks:
    _now = datetime.now(ET)
    b, updated, note = _board(f"{_now:%H}:{_now.minute // 5}")  # cache key changes every 5 min
    if b.empty:
        st.info(f"No app lines for games that haven't started yet ({note}). Lines get tracked from 3 hours "
                "before each tip, so check back in the afternoon.")
    else:
        b = b.copy()
        b["tip_label"] = b.tip.dt.tz_convert(PT).dt.strftime("%-I:%M %p PT")
        age = (pd.Timestamp.now(tz="UTC") - updated).total_seconds() / 60
        n_moves = int((b.move != "").sum())
        st.html('<div class="chips">'
                f'<span class="chip{" live" if age < 15 else ""}">lines {age:.0f} min old · {escape(note)}</span>'
                f'<span class="chip">{b.event_id.nunique()} games · {len(b)} app lines</span>'
                f'<span class="chip{" live" if n_moves else ""}">{n_moves} lagging a sharp move</span></div>')

        t1, t2, t3 = st.columns(3)
        strict = t1.toggle("Strict picks (v2)", value=True,
                           help="Sharp books only, Pinnacle plus one more must post it, no unders when a rotation "
                                "teammate is out, no picks on questionable players, blowout checks, at most 2 per "
                                "game. Combos (pts+reb+ast etc.) need FanDuel + DraftKings instead of Pinnacle "
                                "and get their own 2 per game. Off = the v1 board: every line, with 7% model "
                                "blended in.")
        overs = t2.toggle("Overs only (v3 test)", value=False, disabled=not strict,
                          help="v2's rules, overs only. Unders went 15 for 44 in the first 61 graded picks, "
                               "mostly on players whose minutes jumped. Being tested from Dec 7; not proven.")
        col = "sharp_p" if strict else "combo_p"
        pool = (PB.v3(b) if overs else PB.v2(b)) if strict else b

        # one ranked list across every app: the single best bet is the top row
        moves_only = t3.toggle("Only lines lagging a sharp move", value=False,
                               help="The sharp books changed their line in the last 20 minutes and the app is "
                                    "still on the old number. This is what the phone alerts send.")
        if moves_only:
            pool = pool[pool.move != ""]
        top = pool.sort_values(col, ascending=False).drop_duplicates(["player", "stat"]).head(10)
        st.markdown("#### Best pick right now, all apps")
        if top.empty:
            st.write("Nothing passes the rules right now. Lagging lines show up in the 3 hours before tip and "
                     "last a few minutes, so check back closer to game time.")
        else:
            plate(top.iloc[0], col, PB.APP_NAME[top.iloc[0].app])
            t = top.assign(pick=[f"{'More' if x.side == 'over' else 'Less'} {x.line:g} {PB.STAT_WORD[x.stat]}"
                                 for x in top.itertuples()], app=top.app.map(PB.APP_NAME))
            st.dataframe(t[["player", "pick", "app", col, "move", "game", "tip_label"]], hide_index=True,
                         use_container_width=True, column_config={
                             col: st.column_config.ProgressColumn("Chance it hits", format="percent",
                                                                  min_value=0.5, max_value=0.7),
                             "player": "Player", "pick": "Pick", "app": "App", "game": "Game",
                             "move": "Sharp move", "tip_label": "Tip"})
            st.caption("Ranked by the sharp books' fair chance at the app's line. Each pick needs 54–58% "
                       "to beat the payout.")
        c1, c2 = st.columns([2, 1])
        entry = c1.selectbox("Entry type", list(PB.ENTRIES), index=1,
                             help="Payouts are what each app lists for an all-or-nothing entry. Check the app: "
                                  "they change, and can differ by state.")
        app, n, mult = PB.ENTRIES[entry]
        be = PB.breakeven(n, mult)
        c2.metric("Each pick needs", f"{be:.1%}", help=f"{mult:g}x for {n} picks: (1/{mult:g})^(1/{n})")

        legs, p_all, ev = PB.best_entry(pool, entry, col)
        with st.container(border=True):
            st.markdown(f"#### Best {entry.split(' (')[0]} right now")
            if np.isnan(p_all):
                st.write(f"Not enough picks above {be:.1%} on {PB.APP_NAME[app]} from different games right now.")
            else:
                for r in legs.itertuples():
                    st.markdown(f"- {':green-badge[MORE]' if r.side == 'over' else ':orange-badge[LESS]'} "
                                f"**{r.player}** {r.line:g} {PB.STAT_WORD[r.stat]} · {getattr(r, col):.0%} · "
                                f":gray[{r.game}, {r.tip_label}]")
                m1, m2, m3 = st.columns(3)
                m1.metric("Chance all hit", f"{p_all:.1%}")
                m2.metric("Pays", f"{mult:g}x")
                m3.metric("Expected value per $10", f"{'+' if ev >= 0 else '−'}${abs(10 * ev):.2f}",
                          help="Only true if the probabilities are right. Picks come from different games so they "
                               "don't rise and fall together.")

        f1, f3 = st.columns([1, 1], vertical_alignment="bottom")
        which = f1.selectbox("App", ["All apps", *PB.APP_NAME.values()])
        stat_f = st.segmented_control("Stat", ["All", "Points", "Rebounds", "Assists", "Threes", "Combos"],
                                      default="All")
        exact = f3.toggle("Only lines a sharp book also posts", value=False,
                          help="Skips the estimated ones, which lean on the model")
        v = pool[pool[col] >= be]
        if which and which != "All apps":
            v = v[v.app.map(PB.APP_NAME) == which]
        if stat_f and stat_f != "All":
            codes = {"Points": ["PTS"], "Rebounds": ["REB"], "Assists": ["AST"], "Threes": ["FG3M"],
                     "Combos": ["PRA", "PR", "PA", "RA"]}[stat_f]
            v = v[v.stat.isin(codes)]
        if exact:
            v = v[v.how == "exact"]
        st.markdown(f"#### Lines above {be:.1%} ({len(v)})")
        if v.empty:
            st.write("None right now.")
        cols = st.columns(3)
        show_all = st.toggle(f"Show all {len(v)}", value=False) if len(v) > 12 else True
        for i, r in enumerate((v if show_all else v.head(12)).itertuples()):
            with cols[i % 3]:
                board_card(r, col)

        if strict:
            out = b[b.why != ""]
            capped = len(b) - len(out) - len(pool)
            rest = "unders, repeats or over the 2-per-game cap" if overs else "repeats or over the 2-per-game cap"
            with st.expander(f"Left out by the v2 rules ({len(out)}, plus {capped} {rest})"):
                t = out[["player", "stat", "line", "side", "sharp_p", "why", "game"]].copy()
                st.dataframe(t, hide_index=True, use_container_width=True, column_config={
                    "sharp_p": st.column_config.NumberColumn("Sharp books", format="%.3f"),
                    "why": "Why it's out"})

        with st.expander("Every app line, priced"):
            t = b[["app", "player", "stat", "line", "side", "sharp_p", "combo_p", "model_p", "how", "why",
                   "sharp_lines", "game", "tip_label"]].copy()
            t["app"] = t.app.map(PB.APP_NAME)
            st.dataframe(t, hide_index=True, use_container_width=True, column_config={
                "sharp_p": st.column_config.ProgressColumn("Sharp books", format="%.3f", min_value=0.4, max_value=0.7),
                "combo_p": st.column_config.NumberColumn("v1 blend", format="%.3f"),
                "why": "v2 rules",
                "model_p": st.column_config.NumberColumn("Model", format="%.3f"),
                "sharp_lines": "Sharp books' lines", "tip_label": "Tip"})

    st.markdown("#### Paper track record")
    rows = []
    for label, name, since in [("v3 overs only (from Dec 7)", "picks_v3.parquet", "2026-12-07"),
                               ("Combo arm (PRA, P+R, P+A, R+A)", "picks_combo.parquet", None),
                               ("v2 (from Dec 4)", "picks_v2.parquet", "2026-12-04"),
                               ("v1, every stale line", "picks.parquet", None)]:
        rec = _paper_record(name)
        g = rec.dropna(subset=["hit"]) if rec is not None else pd.DataFrame(columns=["hit", "day"])
        if since:
            g = g[g.day >= since]
        rows.append((label, int(g.hit.sum()), len(g)))
    record_table(rows, 0.536)
    st.html('<p class="note">Graded the morning after by <code>src/lag_study.py</code>. "Likely range" is a 90% '
            "interval: an arm only shows an edge once the whole range sits right of the maple line (53.6%, "
            "Underdog 3-pick). The sharp books price these picks at about 57%, yet v1 has hit 41%: the moments "
            "an app looks stale are mostly moments it was right.</p>")


# ------------------------------------------------------------------ simple view


def away_home(m):
    return m if " @ " in m else " @ ".join(reversed(m.split(" vs. ")))


def tip_pt(hhmm):
    t = datetime.strptime(f"{today} {hhmm}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
    return t, t.astimezone(PT).strftime("%-I:%M %p PT")


def pick_card(r):
    side = "over" if r.gap > 0 else "under"
    price, book = (r.best_over, r.best_over_book) if side == "over" else (r.best_under, r.best_under_book)
    mp = r.model_p_over if side == "over" else 1 - r.model_p_over
    bp = r.market_p_over if side == "over" else 1 - r.market_p_over
    rows = [("Model · books", f"{mp:.0%} · {bp:.0%}"),
            ("Expects", f"{r.median:g} ({int(r.p10)}–{int(r.p90)})")]
    if pd.notna(price):
        rows.append((f"Best price, {BOOKS.get(book, book)}", f"{int(price):+d}"))
    card(r.PLAYER, f"{r.game} · {r.tip_label}", side, f"{r.line:g} {WORD[r.STAT]}", rows)


def todays_leans(lined, now):
    """Today's top 10 leans by the rule the grader uses (settle.py): the latest forecast with a line for each
    prop, ranked by |model − books|. It fills in as each game's lines arrive, about an hour before tip."""
    t = lined.assign(absgap=lined.gap.abs()).sort_values("absgap", ascending=False).head(10)
    body = []
    for r in t.itertuples():
        side = "over" if r.gap > 0 else "under"
        mp = r.model_p_over if side == "over" else 1 - r.model_p_over
        bp = r.market_p_over if side == "over" else 1 - r.market_p_over
        body.append(f'<tr class="{"done" if r.started else ""}"><td>{"started" if r.started else escape(r.tip_label)}</td>'
                    f"<td><b>{escape(r.PLAYER)}</b></td>"
                    f'<td><span class="side {side}">{"OVER" if side == "over" else "UNDER"}</span> '
                    f"{r.line:g} {WORD[r.STAT]}</td><td class=r>{mp:.0%}</td><td class=r>{bp:.0%}</td>"
                    f"<td class=r>{escape(r.game)}</td></tr>")
    st.html('<table class="tbl"><tr><th>Tip</th><th>Player</th><th>Lean</th><th class=r>Model</th>'
            f'<th class=r>Books</th><th class=r>Game</th></tr>{"".join(body)}</table>')
    return len(t)


with tab_simple:
    if latest_today.empty:
        st.info("Nothing for today yet. The early look at the whole slate runs each morning around 6 AM ET.")
    else:
        now = datetime.now(ET)
        b = latest_today.copy()
        b["game"] = b.MATCHUP.map(away_home)
        tips = b.TIP_ET.map(tip_pt)
        b["tip"], b["tip_label"] = tips.str[0], tips.str[1]
        b["started"] = b.tip <= now
        lined = b[b.line.notna()]

        st.markdown("#### Today's top 10 leans")
        if SETTLED.exists():
            _d = pd.read_csv(SETTLED).dropna(subset=["model_right"]).assign(absgap=lambda x: x.gap.abs())
            _t = _d.sort_values("absgap", ascending=False).groupby(_d.generated_at_et.str[:10]).head(10)
            _b = _d[_d.absgap >= 0.10]
            record_table([("Each day's top 10", int(_t.model_right.sum()), len(_t)),
                          ("Model 10+ points off the books", int(_b.model_right.sum()), len(_b)),
                          ("Every lean", int(_d.model_right.sum()), len(_d))], 0.524, first="Model leans so far")
            st.html('<p class="note">These are the model\'s disagreements with the books, not bets. Every row of '
                    "this table is within a coin flip, and bigger disagreements haven't been more accurate. "
                    "A good night (6 of 10) and a bad one (2 of 10) are both normal at 50%.</p>")
        if lined.empty:
            st.info("No leans yet: lines come in about an hour before each tip.")
        else:
            todays_leans(lined, now)
            left = b[~b.started].game.nunique()
            st.caption(f"Graded exactly as shown once the night is over. {left} game(s) still to get lines or tip, "
                       "so later games can push earlier leans off the list." if left else
                       "All of tonight's games have lines: this is the final list that gets graded.")

        # ---- check a bet: any player, any line
        with st.container(border=True):
            st.subheader("Check a bet")
            pool = b[~b.started] if (~b.started).any() else b
            k1, k2, k3, k4 = st.columns([3, 2, 2, 2])
            who = k1.selectbox("Player", sorted(pool.PLAYER.unique()), index=None, placeholder="Type a name")
            what = k2.selectbox("Stat", ["Points", "Rebounds", "Assists"])
            code = {"Points": "PTS", "Rebounds": "REB", "Assists": "AST"}[what]
            side = k3.segmented_control("Side", ["Over", "Under"], default="Over")
            row = pool[(pool.PLAYER == who) & (pool.STAT == code)] if who else pool.iloc[0:0]
            book_line = row.line.iloc[0] if not row.empty and pd.notna(row.line.iloc[0]) else None
            default = book_line if book_line is not None else (float(np.floor(row["median"].iloc[0])) + 0.5
                                                              if not row.empty else 10.5)
            line = k4.number_input("Line", 0.5, 79.5, float(default), 1.0, format="%.1f",
                                   key=f"line_{who}_{code}")
            if who and not row.empty:
                r = row.iloc[0]
                dd = load_dists(today)
                m = dd[(dd.PLAYER == who) & (dd.STAT == code)]
                if m.empty:
                    st.info("No simulated distribution saved for this player yet.")
                else:
                    pmf = np.asarray(m.iloc[-1].pmf)
                    over = pmf[int(np.floor(line)) + 1:].sum()
                    if float(line).is_integer():
                        over = over / max(1 - pmf[int(line)], 1e-9)
                    p = over if side == "Over" else 1 - over
                    fair = (f"{-round(100 * p / (1 - p)):+d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p)}") \
                        if 0.01 < p < 0.99 else "–"
                    a, bb, c = st.columns(3)
                    a.metric(f"Model: chance it hits", f"{p:.0%}")
                    if book_line is not None and line == book_line:
                        mp = r.market_p_over if side == "Over" else 1 - r.market_p_over
                        bb.metric("Sportsbooks' chance", f"{mp:.0%}", help="Average of all books, with their cut removed")
                    else:
                        bb.metric("Sportsbooks' chance", "–", help="Only shown at the books' own line"
                                  + (f" ({book_line:g})" if book_line is not None else ": no line posted yet"))
                    c.metric("Fair odds", fair, help="Odds with no sportsbook cut, if the model were right")
                    st.caption(f"{r.game} · {r.tip_label} · expects about {r['median']:g} {WORD[code]} "
                               f"({int(r.p10)}–{int(r.p90)}) in {r.proj_min:.0f} min"
                               + (f" · books' line {book_line:g}" if book_line is not None else " · no book line yet"))

        upcoming = b[~b.started].sort_values("tip").drop_duplicates("game")
        labels = {f"{g.game} · {g.tip_label}": g.game for g in upcoming.itertuples()}
        game = st.pills("Game", ["All upcoming", *labels], default="All upcoming")
        stat = st.segmented_control("Stat", ["All", "Points", "Rebounds", "Assists"], default="All")
        v = lined[~lined.started]
        if game and game != "All upcoming":
            v = lined[lined.game == labels[game]]
        if stat and stat != "All":
            v = v[v.STAT == {"Points": "PTS", "Rebounds": "REB", "Assists": "AST"}[stat]]
        v = v.assign(absgap=v.gap.abs()).sort_values("absgap", ascending=False)

        st.markdown("#### Upcoming leans by game")
        if v.empty:
            nxt = upcoming[~upcoming.game.isin(lined.game)]
            st.info("No lines yet for the games coming up. "
                    + (f"Next game: **{nxt.game.iloc[0]}** at {nxt.tip_label.iloc[0]}; its lines come in "
                       "about an hour before tip." if not nxt.empty else "That's it for today."))
        else:
            n = 9 if not st.toggle(f"Show all {len(v)}", False) else len(v)
            cols = st.columns(3)
            for i, r in enumerate(v.head(n).itertuples()):
                with cols[i % 3]:
                    pick_card(r)

        early = upcoming[~upcoming.game.isin(lined.game)]
        if not early.empty:
            with st.expander(f"Later today: {len(early)} game(s) without lines yet"):
                for g in early.itertuples():
                    top = b[(b.game == g.game) & (b.STAT == "PTS")].sort_values("median", ascending=False).head(5)
                    st.markdown(f"**{g.game}** · {g.tip_label}  \n" + "  \n".join(
                        f"{r.PLAYER}: about {r.median:g} pts ({int(r.p10)}–{int(r.p90)})" for r in top.itertuples()))

        if lined.started.any():
            with st.expander("Games already started"):
                s_ = lined[lined.started].assign(absgap=lambda d: d.gap.abs()).sort_values("absgap", ascending=False)
                cols = st.columns(3)
                for i, r in enumerate(s_.head(9).itertuples()):
                    with cols[i % 3]:
                        pick_card(r)

    # how the biggest leans from the last graded day turned out
    if SETTLED.exists():
        d = pd.read_csv(SETTLED)
        last = d.generated_at_et.str[:10].max()
        y = d[d.generated_at_et.str.startswith(last)].assign(absgap=lambda x: x.gap.abs())
        y = y.sort_values("absgap", ascending=False).head(10)
        right = int(y.model_right.sum())
        st.markdown(f"#### {datetime.strptime(last, '%Y-%m-%d'):%b %-d} top 10 leans: {right} of {len(y)} right")
        rows = []
        for r in y.itertuples():
            side = "over" if r.gap > 0 else "under"
            miss = abs(r.actual - r.line)
            note = "" if r.model_right else ("just missed" if miss <= 1 else "")
            rows.append(f"<tr><td>{'✓' if r.model_right else '✗'}</td><td><b>{escape(r.PLAYER)}</b></td>"
                        f'<td><span class="side {side}">{side.upper()}</span> {r.line:g} {WORD[r.STAT]}</td>'
                        f"<td class=r>{int(r.actual)}</td><td>{note}</td></tr>")
        st.html('<table class="tbl"><tr><th></th><th>Player</th><th>Lean</th><th class=r>Actual</th><th></th></tr>'
                + "".join(rows) + "</table>")

# ------------------------------------------------------------------ tonight
with tab_tonight:
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Run model now (with lines)", help="Uses about 3 API credits per game that hasn't tipped"):
        run_script(["injury_reports.py", "today"], "Saving injury reports")
        run_script(["predict_today.py"], "Running the model")
    if b2.button("Projections only (free)"):
        run_script(["predict_today.py", "--no-odds"], "Running the model")

    log = load_log()
    day_log = log[log.generated_at_et.str.startswith(today)] if not log.empty else log
    if day_log.empty:
        st.info("No forecasts yet today. They run automatically about an hour before each tip, or press a button above.")
    else:
        latest = (day_log.sort_values("generated_at_et")
                  .drop_duplicates(["GAME_ID", "PLAYER", "STAT"], keep="last"))
        f1, f2, f3, f4 = st.columns([2, 2, 1, 1])
        pick_games = f1.multiselect("Games", sorted(latest.MATCHUP.unique()), placeholder="All games")
        pick_stats = f2.multiselect("Stats", ["PTS", "REB", "AST"], default=["PTS", "REB", "AST"],
                                    format_func=STAT_NAME.get)
        min_gap = f3.slider("Min disagreement", 0.0, 0.3, 0.0, 0.01, help="|model − market| in probability")
        lines_only = f4.toggle("Only props with lines", value=True)

        v = latest[latest.STAT.isin(pick_stats)]
        if pick_games:
            v = v[v.MATCHUP.isin(pick_games)]
        if lines_only:
            v = v[v.line.notna()]
        if min_gap > 0:
            v = v[v.gap.abs() >= min_gap]
        v = v.assign(range=v.p10.astype(int).astype(str) + "–" + v.p90.astype(int).astype(str),
                     absgap=v.gap.abs()).sort_values("absgap", ascending=False)

        st.caption(f"Forecast made {latest.generated_at_et.max()} ET · {len(v)} props shown")
        table = v[["PLAYER", "MATCHUP", "TIP_ET", "STATUS", "STAT", "proj_min", "median", "range", "line",
                   "model_p_over", "market_p_over", "gap", "best_over", "best_under", "books"]]
        sel = st.dataframe(
            table, hide_index=True, use_container_width=True, on_select="rerun", selection_mode="single-row",
            column_config={
                "PLAYER": "Player", "MATCHUP": "Game", "TIP_ET": "Tip (ET)", "STATUS": "Injury status",
                "STAT": "Stat", "proj_min": st.column_config.NumberColumn("Proj. min", format="%.1f"),
                "median": st.column_config.NumberColumn("Median", format="%.0f"),
                "range": st.column_config.TextColumn("80% range"),
                "line": st.column_config.NumberColumn("Line", format="%.1f"),
                "model_p_over": st.column_config.ProgressColumn("Model P(over)", min_value=0, max_value=1, format="percent"),
                "market_p_over": st.column_config.ProgressColumn("Market P(over)", min_value=0, max_value=1, format="percent"),
                "gap": st.column_config.NumberColumn("Model − market", format="%+.2f"),
                "best_over": st.column_config.NumberColumn("Best over", format="%+d"),
                "best_under": st.column_config.NumberColumn("Best under", format="%+d"),
                "books": "Books",
            })

        rows = sel.selection.rows if sel and sel.selection else []
        if rows:
            r = table.iloc[rows[0]]
            d = load_dists(today)
            m = d[(d.PLAYER == r.PLAYER) & (d.STAT == r.STAT)]
            if not m.empty:
                pmf = np.asarray(m.iloc[-1].pmf)
                hi = int(max(np.nonzero(pmf > 0.002)[0].max() + 1, (r.line or 0) + 3))
                chart_df = pd.DataFrame({"value": np.arange(hi), "prob": pmf[:hi]})
                if pd.notna(r.line):
                    chart_df["side"] = np.where(chart_df.value > r.line, "over", "under")
                else:
                    chart_df["side"] = "projection"
                bars = alt.Chart(chart_df).mark_bar().encode(
                    x=alt.X("value:O", title=STAT_NAME[r.STAT]),
                    y=alt.Y("prob:Q", title="Probability", axis=alt.Axis(format="%")),
                    color=alt.Color("side:N", scale=alt.Scale(domain=["under", "over", "projection"],
                                                              range=["#94a3b8", "#2563eb", "#2563eb"]), legend=None),
                    tooltip=["value", alt.Tooltip("prob", format=".1%")])
                st.subheader(f"{r.PLAYER}: {STAT_NAME[r.STAT]}" + (f" (line {r.line})" if pd.notna(r.line) else ""))
                st.altair_chart(bars, use_container_width=True)
                if pd.notna(r.line):
                    st.write(f"Model: **{r.model_p_over:.0%}** over · Market (margin removed): **{r.market_p_over:.0%}** over")
        else:
            st.caption("Click a row to see that player's full projected distribution.")

# ------------------------------------------------------------------ track record
with tab_record:
    if st.button("Grade finished games now"):
        from predict_today import current_season
        run_script(["pull_gamelogs.py", current_season()], "Refreshing box scores")
        run_script(["settle.py"], "Grading forecasts")
    if not SETTLED.exists():
        st.info("Nothing graded yet. Forecasts are graded each morning once box scores are in.")
    else:
        d = pd.read_csv(SETTLED)
        y = d.went_over
        bm, bk = np.mean((d.model_p_over - y) ** 2), np.mean((d.market_p_over - y) ** 2)
        big = d[d.gap.abs() >= 0.08]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Props graded", f"{len(d):,}")
        k2.metric("Brier: model", f"{bm:.4f}", f"{bm - bk:+.4f} vs market", delta_color="inverse")
        k3.metric("Brier: market", f"{bk:.4f}")
        k4.metric("Big disagreements right", f"{big.model_right.mean():.0%}" if len(big) else "–",
                  help="When the model and market differed by 8+ points, how often the model was on the right side")
        d["day"] = d.generated_at_et.str[:10]
        daily = d.groupby("day").apply(lambda g: pd.Series({
            "model": np.mean((g.model_p_over - g.went_over) ** 2),
            "market": np.mean((g.market_p_over - g.went_over) ** 2), "n": len(g)}), include_groups=False).reset_index()
        daily[["model", "market"]] = daily[["model", "market"]].mul(daily.n, axis=0).cumsum().div(daily.n.cumsum(), axis=0)
        long = daily.melt(id_vars=["day", "n"], value_vars=["model", "market"], var_name="who", value_name="brier")
        st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
            x=alt.X("day:O", title="Day"), y=alt.Y("brier:Q", title="Running Brier score (lower is better)",
                                                   scale=alt.Scale(zero=False)),
            color=alt.Color("who:N", title=None)), use_container_width=True)
        st.caption("One night is noise. It takes hundreds of graded props before these numbers mean much.")
        st.dataframe(d[["day", "PLAYER", "STAT", "line", "actual", "model_p_over", "market_p_over", "gap", "model_right"]]
                     .sort_values("day", ascending=False), hide_index=True, use_container_width=True)

# ------------------------------------------------------------------ automation
with tab_auto:
    loaded = subprocess.run(["launchctl", "list"], capture_output=True, text=True).stdout
    on = "com.nbaprops.auto" in loaded
    st.write(("**Automatic runs are on.** " if on else "**Automatic runs are off.** ") +
             "Every 30 minutes the Mac checks for games tipping in the next 75 minutes, saves the latest "
             "injury reports, runs the model and pulls those games' lines. Each morning it refreshes box scores "
             "and grades yesterday's forecasts. The Mac has to be awake for it to run.")
    st.code("./install_schedule.sh      # turn on\n./install_schedule.sh off  # turn off", language="bash")
    if AUTO_LOG.exists():
        st.subheader("Recent activity")
        st.code("".join(AUTO_LOG.read_text().splitlines(keepends=True)[-40:]) or "(empty)")

# ------------------------------------------------------------------ how to read this
with tab_how:
    st.markdown("""
### What a prop is
A sportsbook posts a number, like **Tyrese Maxey 26.5 points**. You can bet he scores **over** (27 or more)
or **under** (26 or fewer). The .5 means there's no tie.

### What the odds mean
- **−110** means you bet $110 to win $100 (or $10 to win $9.09). The minus side is the favorite.
- **+120** means you bet $100 to win $120 (or $10 to win $12).
- Odds have the sportsbook's cut built in. On these props it averages about **7%**, which is why you need to win
  more than half your bets just to break even.

### What the model does
It looks at each player's recent minutes, how productive he's been per minute, the opponent, pace, rest, and who's
injured on the official injury report, then simulates the game thousands of times. That gives a range of likely
outcomes and a chance of going over the line.

### What "the sportsbooks think" means
We take the over and under prices from every book, remove their cut, and average them. That's the betting
market's best guess, and it's usually very good.

### How good is the model?
Honestly: not good enough to beat the books. Over two seasons and about 120,000 props:
- The sportsbooks' numbers were more accurate than the model's.
- When they disagreed, the model's side won about **51.5%** of the time, short of the ~52.4% needed to break even.
- Bigger disagreements were not more accurate.

### The one thing that does help
**Shopping for the best price.** Different books post slightly different odds on the same prop. Always taking the
best one cut the average loss from about 7% to about 1% in testing. That's why each card shows the best price.

### Keep it responsible
Sports betting isn't legal in California. If you're somewhere it is, only bet money you're fine losing.
Free, confidential help: **1-800-GAMBLER**.
""")
