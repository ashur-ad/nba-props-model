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


@st.cache_data
def load_log():
    if not LOG.exists():
        return pd.DataFrame()
    d = pd.read_csv(LOG, dtype={"GAME_ID": str})
    d["GAME_ID"] = d.GAME_ID.str.zfill(10)
    return d


@st.cache_data
def load_dists(day):
    p = ROOT / "data" / "dists" / f"{day}.parquet"
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


st.title("NBA props model")
st.caption("Research tool. In two seasons of backtests the closing market was more accurate than this model, "
           "and following its leans lost money after the books' margin. Treat disagreements as questions, not picks.")

s = status()
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last forecast (ET)", s.get("last_run_et", "never"))
c2.metric("Last automatic check (ET)", s.get("last_check_et", "never"))
c3.metric("Odds API credits left", s.get("credits_remaining", "?"))
c4.metric("Box scores refreshed", s.get("gamelogs_refreshed", "not yet"))

tab_tonight, tab_record, tab_auto = st.tabs(["Tonight", "Track record", "Automation"])

# ------------------------------------------------------------------ tonight
with tab_tonight:
    today = datetime.now(ET).strftime("%Y-%m-%d")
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
