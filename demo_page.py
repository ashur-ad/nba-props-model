"""Public demo: runs with no API keys and no downloaded data.

Shows a saved snapshot of the model's projections (model output only; the
sportsbook lines aren't included because the odds data can't be redistributed)
plus the backtest results. Used automatically when the app finds no local
forecast log, e.g. on Streamlit Community Cloud.
"""
import json
import urllib.request
from datetime import datetime
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
WORD = {"PTS": "points", "REB": "rebounds", "AST": "assists"}
NAME = {"PTS": "Points", "REB": "Rebounds", "AST": "Assists"}
REPO = "https://github.com/ashur-ad/nba-props-model"


LIVE = "https://raw.githubusercontent.com/ashur-ad/nba-props-model/demo-data/"


@st.cache_data(ttl=600)
def load():
    """Today's projections from the demo-data branch (updated by the author's Mac through the day),
    falling back to the snapshot bundled with the repo."""
    try:
        with urllib.request.urlopen(LIVE + "meta.json", timeout=10) as r:
            meta = json.load(r)
        proj = pd.read_csv(LIVE + "projections.csv", dtype={"GAME_ID": str})
        dist = pd.read_parquet(LIVE + "dists.parquet")
        return proj, dist, meta
    except Exception:
        proj = pd.read_csv(ROOT / "demo" / "projections.csv", dtype={"GAME_ID": str})
        dist = pd.read_parquet(ROOT / "demo" / "dists.parquet")
        return proj, dist, {"day": proj.generated_at_et.max()[:10], "updated_et": proj.generated_at_et.max(),
                            "games": proj.GAME_ID.nunique()}


def p_over(pmf, line):
    pmf = np.asarray(pmf)
    over = pmf[int(np.floor(line)) + 1:].sum()
    if float(line).is_integer():
        push = pmf[int(line)] if int(line) < len(pmf) else 0
        return over / max(1 - push, 1e-9)
    return over


def render():
    proj, dist, meta = load()
    when = datetime.strptime(meta["day"], "%Y-%m-%d").strftime("%b %-d, %Y")
    st.title("🏀 NBA player props model")
    st.markdown(
        f"A forecasting and market-efficiency study by **Ashur Adamov**. "
        f"[Code]({REPO}) · [Write-up]({REPO}/blob/main/WRITEUP.md)")
    st.info(f"**This is a demo.** It shows the model's projections for {meta['games']} game(s) on {when} "
            f"(last updated {meta['updated_et']} ET). The full version also pulls sportsbook lines, but those "
            "can't be shared publicly, so here you can type in any line yourself and see the model's chance "
            "of the over.")

    t1, t2, t3 = st.tabs(["Try the model", "Results vs. the market", "How it works"])

    with t1:
        c1, c2, c3 = st.columns(3)
        game = c1.selectbox("Game", ["All games"] + sorted(proj.MATCHUP.unique()))
        stat = c2.selectbox("Stat", ["Points", "Rebounds", "Assists"])
        code = {"Points": "PTS", "Rebounds": "REB", "Assists": "AST"}[stat]
        v = proj[proj.STAT == code]
        if game != "All games":
            v = v[v.MATCHUP == game]
        v = v.sort_values("mean", ascending=False)
        player = c3.selectbox("Player", v.PLAYER.tolist())

        r = v[v.PLAYER == player].iloc[0]
        pmf = np.asarray(dist[(dist.PLAYER == player) & (dist.STAT == code)].iloc[-1].pmf)
        st.subheader(f"{player}: {stat.lower()}")
        st.caption(f"{r.MATCHUP} · {r.proj_min:.0f} projected minutes"
                   + (f" · injury report: {r.STATUS}" if r.STATUS not in ("Not listed", "No report") else ""))
        default = float(np.floor(r["median"])) + 0.5
        line = st.number_input("Try a line", min_value=0.5, max_value=79.5, value=default, step=1.0, format="%.1f",
                               help="Sportsbook lines usually end in .5 so there's no tie")
        po = p_over(pmf, line)
        m1, m2, m3 = st.columns(3)
        m1.metric("Model's chance of OVER", f"{po:.0%}")
        m2.metric("Most likely range", f"{int(r.p10)}–{int(r.p90)}", help="80% of simulated games land here")
        m3.metric("Fair odds for the over", f"{_american(po)}", help="Odds with no sportsbook margin, implied by the model")
        hi = int(max(np.nonzero(pmf > 0.002)[0].max() + 1, line + 3))
        df = pd.DataFrame({"value": np.arange(hi), "prob": pmf[:hi]})
        df["side"] = np.where(df.value > line, "over", "under")
        st.altair_chart(alt.Chart(df).mark_bar().encode(
            x=alt.X("value:O", title=stat), y=alt.Y("prob:Q", title="Probability", axis=alt.Axis(format="%")),
            color=alt.Color("side:N", scale=alt.Scale(domain=["under", "over"], range=["#94a3b8", "#2563eb"]),
                            legend=None),
            tooltip=["value", alt.Tooltip("prob", format=".1%")]), use_container_width=True)
        st.caption("Each bar is how often that exact number came up in 8,000 simulated games.")

        st.markdown("#### All projections")
        st.dataframe(v[["PLAYER", "MATCHUP", "proj_min", "median", "p10", "p90"]], hide_index=True,
                     use_container_width=True, column_config={
                         "PLAYER": "Player", "MATCHUP": "Game",
                         "proj_min": st.column_config.NumberColumn("Proj. minutes", format="%.1f"),
                         "median": st.column_config.NumberColumn(f"Median {stat.lower()}", format="%.0f"),
                         "p10": st.column_config.NumberColumn("Low (10%)", format="%d"),
                         "p90": st.column_config.NumberColumn("High (90%)", format="%d")})

    with t2:
        a, b, c, d = st.columns(4)
        a.metric("Props tested", "120,503")
        b.metric("Brier: market", "0.247", help="Lower is better")
        c.metric("Brier: model", "0.256", "+0.009 vs market", delta_color="inverse")
        d.metric("Model side won when they disagreed", "51.5%", help="About 52.4% is needed to break even")
        st.markdown(
            "**Bottom line:** the model beat a simple baseline by 9%, but the betting market's closing prices "
            "were more accurate. The model added a small amount of information beyond the market and predicted "
            "which way morning lines moved 64% of the time, but never by enough to overcome the books' margin.")
        st.image(str(ROOT / "reports" / "market_calibration.png"),
                 caption="Predicted vs. actual over rate. The market (gray) follows the diagonal; the model's "
                         "strong disagreements mostly don't hold up.")
        st.image(str(ROOT / "reports" / "calibration.png"),
                 caption="Against a naive last-10-game baseline, the model is far better calibrated.")
        st.markdown(f"Full details: [WRITEUP.md]({REPO}/blob/main/WRITEUP.md)")

    with t3:
        st.markdown("""
**The question:** can a model built only on free public data predict NBA player stats better than the betting market?

**How it predicts a stat line:**
1. **Minutes.** How long he'll play, given recent minutes, rest, the matchup, and who's out on the official injury report.
2. **Production per minute.** His recent rate, pulled toward the league average for similar players when he has little history.
3. **Matchup.** Adjustments for opponent defense, pace, home court and back-to-backs.
4. **Simulation.** Thousands of simulated games give a full range of outcomes, not just one guess.

**How it was tested:** month-by-month on games the model had never seen, using only information that was public before tip-off,
then compared against 120,000 real sportsbook prices with their margin removed.

**Data:** NBA box scores (stats.nba.com), every official NBA injury report PDF, and historical prop prices from 9 US sportsbooks.
""")
        st.caption("Research project. Not betting advice.")


def _american(p):
    p = min(max(p, 0.01), 0.99)
    return f"{-round(100 * p / (1 - p)):+d}" if p >= 0.5 else f"+{round(100 * (1 - p) / p)}"
