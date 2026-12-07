"""Project tonight's games and compare with the current sportsbook lines.

  .venv/bin/python src/predict_today.py              # today's games that haven't tipped yet
  .venv/bin/python src/predict_today.py --no-odds    # projections only, spends no API credits

Steps: refresh nothing (run pull_gamelogs.py and injury_reports.py today first),
add tonight's games as unplayed rows, build features with the latest injury
report posted 30+ minutes before each tip, fit the model on every game before
today, simulate, then (optionally) pull current lines (about 3 credits per game)
and line up model vs. market.

Every run appends to forecasts/forecast_log.csv with a timestamp, so the
predictions are on record before the games are played. This is a research log,
not betting advice: the backtests found no edge over the closing market.
"""
import argparse
import warnings
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import features as F
from market import decimal, implied, norm
from model import COMBOS, STATS, PropModel
from pull_odds import api_key

warnings.filterwarnings("ignore", category=DeprecationWarning)
ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")


def current_season(d=None) -> str:
    d = d or datetime.now(ET)
    y = d.year if d.month >= 8 else d.year - 1
    return f"{y}-{(y + 1) % 100:02d}"


SEASON = current_season()
LOG = ROOT / "forecasts" / "forecast_log.csv"
DISTS = ROOT / "data" / "dists"           # full simulated distributions, for the app's charts
STATUS = ROOT / "data" / "status.json"     # last run time and API credits, for the app
PMF_MAX = 130                              # top of the saved distributions (big PRA nights pass 80)
ODDS = "https://api.the-odds-api.com/v4/sports/basketball_nba"
ALL_MARKETS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST"}
LOG_COLS = ["generated_at_et", "GAME_ID", "TIP_ET", "MATCHUP", "PLAYER", "STATUS", "STAT", "proj_min", "mean",
            "p10", "median", "p90", "line", "model_p_over", "market_p_over", "gap", "lean",
            "best_over", "best_under", "books", "best_over_book", "best_under_book"]


def markets() -> dict:
    """Markets to pull. Set ODDS_MARKETS=player_points in .env to spend 1 credit per game instead of 3."""
    env = ROOT / ".env"
    chosen = None
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("ODDS_MARKETS="):
                chosen = [m.strip() for m in line.split("=", 1)[1].split(",") if m.strip()]
    return {m: ALL_MARKETS[m] for m in (chosen or ALL_MARKETS) if m in ALL_MARKETS}


def save_status(**kw):
    import json
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    cur = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    cur.update(kw)
    STATUS.write_text(json.dumps(cur, indent=1, default=str))


def schedule(day: str) -> pd.DataFrame:
    """Tonight's games from ESPN (stats.nba.com blocks cloud servers and is flaky from home)."""
    import espn
    return espn.schedule(day)


def upcoming_rows(games: pd.DataFrame, day: str):
    """Unplayed player and team rows for tonight, so features can be built for them."""
    p, t = F.load_logs()
    teams = t.drop_duplicates("TEAM_ID").set_index("TEAM_ID")[["TEAM_ABBREVIATION", "TEAM_NAME"]]
    t = t.sort_values("GAME_DATE")
    last_team = p.sort_values("GAME_DATE").groupby("PLAYER_ID").TEAM_ID.last()
    prow, trow = [], []
    for g in games.itertuples():
        for tid, oid, home in [(g.HOME_TEAM_ID, g.VISITOR_TEAM_ID, True), (g.VISITOR_TEAM_ID, g.HOME_TEAM_ID, False)]:
            ab, oab = teams.loc[tid, "TEAM_ABBREVIATION"], teams.loc[oid, "TEAM_ABBREVIATION"]
            matchup = f"{ab} vs. {oab}" if home else f"{ab} @ {oab}"
            base = dict(TEAM_ID=tid, TEAM_ABBREVIATION=ab, TEAM_NAME=teams.loc[tid, "TEAM_NAME"],
                        GAME_ID=g.GAME_ID, GAME_DATE=pd.Timestamp(day), MATCHUP=matchup, SEASON=SEASON)
            trow.append(base)
            recent = t[t.TEAM_ID == tid].GAME_ID.tail(10)
            roster = p[(p.TEAM_ID == tid) & p.GAME_ID.isin(recent)][["PLAYER_ID", "PLAYER_NAME"]].drop_duplicates("PLAYER_ID")
            roster = roster[roster.PLAYER_ID.map(last_team) == tid]  # skip players traded away
            for r in roster.itertuples():
                prow.append({**base, "PLAYER_ID": r.PLAYER_ID, "PLAYER_NAME": r.PLAYER_NAME})
    return pd.DataFrame(prow), pd.DataFrame(trow)


def market_lines(games: pd.DataFrame) -> pd.DataFrame:
    key = api_key()
    ev = requests.get(f"{ODDS}/events", params={"apiKey": key}, timeout=30).json()
    teams = F.load_logs()[1].drop_duplicates("TEAM_ID").set_index("TEAM_ID").TEAM_NAME.to_dict()
    want = {(teams[g.HOME_TEAM_ID], teams[g.VISITOR_TEAM_ID]): g.GAME_ID for g in games.itertuples()}
    rows, mk_map = [], markets()
    for e in ev:
        gid = want.get((e["home_team"], e["away_team"]))
        if gid is None:
            continue
        r = requests.get(f"{ODDS}/events/{e['id']}/odds", timeout=30,
                         params={"apiKey": key, "regions": "us", "markets": ",".join(mk_map), "oddsFormat": "american"})
        if r.status_code != 200:
            print(f"  odds HTTP {r.status_code} for {e['away_team']} @ {e['home_team']}")
            continue
        left = r.headers.get("x-requests-remaining")
        save_status(credits_remaining=left)
        print(f"  lines for {e['away_team']} @ {e['home_team']} (credits left {left})")
        for bk in r.json().get("bookmakers", []):
            for mk in bk["markets"]:
                for o in mk["outcomes"]:
                    rows.append(dict(GAME_ID=gid, book=bk["key"], STAT=mk_map.get(mk["key"]), NAME=norm(o["description"]),
                                     side=o["name"], line=o.get("point"), price=o["price"]))
    if not rows:
        return pd.DataFrame()
    d = pd.DataFrame(rows)
    two = d.pivot_table(index=["GAME_ID", "book", "STAT", "NAME", "line"], columns="side", values="price", aggfunc="last").dropna().reset_index()
    qo, qu = implied(two.Over), implied(two.Under)
    two["p_fair"] = qo / (qo + qu)
    modal = two.groupby(["GAME_ID", "STAT", "NAME"]).line.agg(lambda s: s.value_counts().index[0]).rename("mkt_line")
    two = two.join(modal, on=["GAME_ID", "STAT", "NAME"])
    at = two[two.line == two.mkt_line]
    keys = ["GAME_ID", "STAT", "NAME"]
    out = at.groupby(keys).agg(
        line=("line", "first"), market_p_over=("p_fair", "mean"), best_over=("Over", "max"),
        best_under=("Under", "max"), books=("book", "nunique")).reset_index()
    # which book offers each best price
    bo = at.loc[at.groupby(keys).Over.idxmax(), keys + ["book"]].rename(columns={"book": "best_over_book"})
    bu = at.loc[at.groupby(keys).Under.idxmax(), keys + ["book"]].rename(columns={"book": "best_under_book"})
    return out.merge(bo, on=keys).merge(bu, on=keys)


def already_logged(day: str) -> set:
    if not LOG.exists():
        return set()
    log = pd.read_csv(LOG, dtype={"GAME_ID": str}, usecols=["generated_at_et", "GAME_ID", "line"])
    log = log[log.generated_at_et.str.startswith(day) & log.line.notna()]
    return set(log.GAME_ID.str.zfill(10))


def run(no_odds: bool = False, within: int | None = None, skip_done: bool = False, quiet: bool = False,
        game_ids=None):
    """within: only games tipping in the next N minutes. skip_done: skip games already logged today with lines."""
    now = datetime.now(ET)
    day = now.strftime("%Y-%m-%d")
    games = schedule(day)
    games = games[games.TIP > now + pd.Timedelta(minutes=10)]
    if within is not None:
        games = games[games.TIP <= now + pd.Timedelta(minutes=within)]
    if skip_done:
        games = games[~games.GAME_ID.isin(already_logged(day))]
    if game_ids is not None:
        games = games[games.GAME_ID.isin(game_ids)]
    save_status(last_check_et=now.strftime("%Y-%m-%d %H:%M"))
    if games.empty:
        print("No games to run right now.")
        return None
    print(f"{len(games)} upcoming games")
    extra = upcoming_rows(games, day)
    df = F.build("tip", extra=extra)
    today = df[(df.GAME_DATE == pd.Timestamp(day)) & df.GAME_ID.isin(games.GAME_ID)].copy()
    today = today[~today.STATUS.isin(["Out", "Doubtful"]) & today.F_MIN_EW15.notna() & (today.F_N_GAMES >= 3)]
    model = PropModel().fit(df[df.GAME_DATE < pd.Timestamp(day)])
    sims = model.simulate(today, n_sims=8000, seed=int(now.timestamp()))

    out = []
    for i, r in enumerate(today.itertuples()):
        for s in STATS:
            x = sims[s][i]
            out.append(dict(PLAYER=r.PLAYER_NAME, NAME=norm(r.PLAYER_NAME), GAME_ID=r.GAME_ID, MATCHUP=r.MATCHUP,
                            STATUS=r.STATUS, STAT=s, proj_min=round(float(sims["MIN"][i].mean()), 1),
                            mean=round(float(x.mean()), 1), p10=int(np.percentile(x, 10)),
                            median=float(np.median(x)), p90=int(np.percentile(x, 90)), _sims=x))
    proj = pd.DataFrame(out)
    proj["TIP_ET"] = proj.GAME_ID.map(games.set_index("GAME_ID").TIP.dt.strftime("%H:%M"))

    # store each player's simulated distribution so the app can draw it
    DISTS.mkdir(parents=True, exist_ok=True)
    # (combos too, for pricing app combo lines; they stay out of the forecast log, which has no combo lines)
    combo = [dict(PLAYER=r.PLAYER_NAME, GAME_ID=r.GAME_ID, STAT=c, _sims=sims[c][i])
             for i, r in enumerate(today.itertuples()) for c in COMBOS]
    d = pd.concat([proj[["PLAYER", "GAME_ID", "STAT", "_sims"]], pd.DataFrame(combo)], ignore_index=True)
    pmf = pd.DataFrame({"PLAYER": d.PLAYER, "GAME_ID": d.GAME_ID, "STAT": d.STAT,
                        "pmf": [np.bincount(np.clip(x, 0, PMF_MAX), minlength=PMF_MAX + 1) / len(x) for x in d._sims]})
    pmf_path = DISTS / f"{day}.parquet"
    if pmf_path.exists():
        old = pd.read_parquet(pmf_path)
        pmf = pd.concat([old[~old.GAME_ID.isin(pmf.GAME_ID)], pmf], ignore_index=True)
    pmf.to_parquet(pmf_path, index=False)

    if not no_odds:
        lines = market_lines(games)
        if not lines.empty:
            proj = proj.merge(lines, on=["GAME_ID", "STAT", "NAME"], how="left")
            has = proj.line.notna()
            proj.loc[has, "model_p_over"] = [float((x > L).mean() / max(1 - (x == L).mean(), 1e-9))
                                             for x, L in zip(proj[has]._sims, proj[has].line)]
            ev_o = proj.model_p_over * decimal(proj.best_over) - 1
            ev_u = (1 - proj.model_p_over) * decimal(proj.best_under) - 1
            proj["lean"] = np.where(proj.line.isna(), None, np.where(ev_o >= ev_u, "over", "under"))
            proj["gap"] = (proj.model_p_over - proj.market_p_over).round(3)

    proj = proj.drop(columns=["_sims", "NAME"])
    proj.insert(0, "generated_at_et", now.strftime("%Y-%m-%d %H:%M"))
    proj = proj.reindex(columns=LOG_COLS)  # fixed columns so every append lines up
    LOG.parent.mkdir(exist_ok=True)
    if LOG.exists() and pd.read_csv(LOG, nrows=0).columns.tolist() != LOG_COLS:
        # columns changed since the log was started: rewrite it once with the new header
        pd.read_csv(LOG, dtype={"GAME_ID": str}).reindex(columns=LOG_COLS).to_csv(LOG, index=False)
    proj.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)
    save_status(last_run_et=now.strftime("%Y-%m-%d %H:%M"), last_run_games=len(games))
    if quiet:
        return proj

    pd.set_option("display.width", 200)
    cols = ["PLAYER", "MATCHUP", "STAT", "proj_min", "p10", "median", "p90"]
    if proj.line.notna().any():
        cols += ["line", "model_p_over", "market_p_over", "gap"]
        show = proj[proj.line.notna()].copy()
        show["model_p_over"] = show.model_p_over.round(2)
        show["market_p_over"] = show.market_p_over.round(2)
        print(f"\n{len(show)} props with lines. Biggest disagreements (model minus market):")
        print(show.reindex(show.gap.abs().sort_values(ascending=False).index)[cols].head(15).to_string(index=False))
    else:
        print(proj[proj.STAT == "PTS"].sort_values("mean", ascending=False)[cols].head(20).to_string(index=False))
    print(f"\nSaved {len(proj)} rows to {LOG.relative_to(ROOT)}")
    return proj


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-odds", action="store_true")
    ap.add_argument("--within", type=int, help="only games tipping in the next N minutes")
    ap.add_argument("--skip-done", action="store_true", help="skip games already logged today with lines")
    a = ap.parse_args()
    run(a.no_odds, a.within, a.skip_done)
