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

st.set_page_config(page_title="NBA props model", page_icon="🏀", layout="wide")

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


st.title("🏀 NBA props model")


@st.fragment(run_every="2m")
def _watch_for_new_forecasts():
    """Reload the page on its own when the background job writes new forecasts."""
    m = LOG.stat().st_mtime if LOG.exists() else 0
    if st.session_state.setdefault("_log_mtime", m) != m:
        st.session_state["_log_mtime"] = m
        st.rerun(scope="app")


_watch_for_new_forecasts()

s = status()
st.caption(f"Last forecast {s.get('last_run_et', 'never')} ET · updates automatically about an hour before each game · "
           f"{s.get('credits_remaining', '?')} odds credits left")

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

tab_simple, tab_tonight, tab_record, tab_auto, tab_how = st.tabs(
    ["Simple view", "Full table", "Track record", "Automation", "How to read this"])

# ------------------------------------------------------------------ simple view
with tab_simple:
    st.warning("**This is not a picks service.** In two seasons of testing, when this model disagreed with the "
               "sportsbooks, the model's side won about **51.5%** of the time. You need about 52.4% just to break "
               "even at normal odds. Bigger disagreements were **not** more accurate. Use this to understand props "
               "and compare prices, not to decide bets.")
    v = latest_today[latest_today.line.notna()] if not latest_today.empty else latest_today
    # games with only an early look so far (lines get added about an hour before tip)
    early = latest_today[~latest_today.GAME_ID.isin(v.GAME_ID)] if not latest_today.empty else latest_today
    if not early.empty:
        with st.expander(f"Early look: {early.GAME_ID.nunique()} more game(s) later today, sportsbook lines "
                         "added about an hour before each tip", expanded=v.empty):
            for gid, g in early.sort_values("TIP_ET").groupby("GAME_ID", sort=False):
                top = g[g.STAT == "PTS"].sort_values("median", ascending=False).head(6)
                name = next((m for m in g.MATCHUP.unique() if " @ " in m), g.MATCHUP.iloc[0])
                st.markdown(f"**{name}** · tips {g.TIP_ET.iloc[0]} ET  \n" + "  \n".join(
                    f"{r.PLAYER}: about {r.median:g} pts ({int(r.p10)}–{int(r.p90)}), "
                    f"{r.proj_min:.0f} min" for r in top.itertuples()))
    if v.empty:
        st.info("No props with sportsbook lines yet today. They appear about an hour before each game.")
    else:
        games = sorted(v.MATCHUP.map(lambda m: m.replace(" vs. ", " @ ") if " @ " in m else
                                     " @ ".join(reversed(m.split(" vs. ")))).unique())
        c1, c2, c3 = st.columns([2, 2, 2])
        game = c1.selectbox("Game", ["All games"] + games)
        stat = c2.selectbox("Stat", ["All", "Points", "Rebounds", "Assists"])
        player = c3.text_input("Search a player", placeholder="e.g. Maxey")
        if game != "All games":
            a, h = game.split(" @ ")
            v = v[v.MATCHUP.isin([f"{a} @ {h}", f"{h} vs. {a}"])]
        if stat != "All":
            v = v[v.STAT == {"Points": "PTS", "Rebounds": "REB", "Assists": "AST"}[stat]]
        if player:
            v = v[v.PLAYER.str.contains(player, case=False)]
        v = v.assign(absgap=v.gap.abs()).sort_values("absgap", ascending=False)
        st.caption(f"{len(v)} props, biggest disagreements first.")
        for r in v.head(40).itertuples():
            lean = "OVER" if r.gap > 0 else "UNDER"
            agree = r.absgap < 0.03
            with st.container(border=True):
                left, right = st.columns([3, 2])
                left.markdown(f"### {r.PLAYER} — {r.line:g} {WORD[r.STAT]}")
                left.caption(f"{r.MATCHUP} · tips {r.TIP_ET} ET" + (f" · injury report: {r.STATUS}"
                                                                      if r.STATUS not in ("Not listed", "No report") else ""))
                left.markdown(f"The model expects about **{r.median:g} {WORD[r.STAT]}** "
                              f"(usually somewhere between {int(r.p10)} and {int(r.p90)}), "
                              f"in about {r.proj_min:.0f} minutes.")
                left.markdown(f"Chance he goes **over {r.line:g}**: model **{r.model_p_over:.0%}**, "
                              f"sportsbooks **{r.market_p_over:.0%}**.")
                if agree:
                    right.success("Model and sportsbooks basically agree.")
                else:
                    right.info(f"Model leans **{lean}** ({r.absgap * 100:.0f} percentage points away from the books). "
                               "Remember: in testing, leans like this won about half the time.")
                right.markdown(f"Best over price: {odds_text(r.best_over, r.best_over_book)}  \n"
                               f"Best under price: {odds_text(r.best_under, r.best_under_book)}")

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
