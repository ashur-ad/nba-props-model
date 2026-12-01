"""Schedule and box scores from ESPN's public JSON API.

stats.nba.com blocks cloud servers (and is flaky from home too), so day-to-day
updates use ESPN instead. Rows are written in the same format as the
stats.nba.com game logs, so the rest of the pipeline doesn't change:
  * teams map to NBA team IDs by full name
  * players map to NBA player IDs by normalized name (new players get an ID of
    900,000,000 + their ESPN ID)
  * games keep ESPN's event ID, zero-padded to 10 characters
"""
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from market import norm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
ET = ZoneInfo("America/New_York")
API = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"
NAME_FIX = {"LA Clippers": "LA Clippers", "Los Angeles Clippers": "LA Clippers"}


def _get(path, **params):
    for attempt in range(4):
        try:
            r = requests.get(f"{API}/{path}", params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception:
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def _teams():
    t = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("team_logs_*.parquet"))])
    t = t.drop_duplicates("TEAM_ID", keep="last")
    return t.set_index("TEAM_NAME")[["TEAM_ID", "TEAM_ABBREVIATION"]]


def _team(comp, teams):
    name = NAME_FIX.get(comp["team"]["displayName"], comp["team"]["displayName"])
    return int(teams.loc[name, "TEAM_ID"]), teams.loc[name, "TEAM_ABBREVIATION"], name


def scoreboard(day: str) -> list:
    return _get("scoreboard", dates=day.replace("-", "")).get("events", [])


def schedule(day: str) -> pd.DataFrame:
    """Same shape as predict_today.schedule: GAME_ID, HOME_TEAM_ID, VISITOR_TEAM_ID, TIP (ET)."""
    teams, rows = _teams(), []
    for e in scoreboard(day):
        comps = e["competitions"][0]["competitors"]
        home = next(c for c in comps if c["homeAway"] == "home")
        away = next(c for c in comps if c["homeAway"] == "away")
        rows.append(dict(GAME_ID=str(e["id"]).zfill(10), HOME_TEAM_ID=_team(home, teams)[0],
                         VISITOR_TEAM_ID=_team(away, teams)[0],
                         TIP=pd.Timestamp(e["date"]).tz_convert(ET)))
    return pd.DataFrame(rows, columns=["GAME_ID", "HOME_TEAM_ID", "VISITOR_TEAM_ID", "TIP"])


def _split(s):
    a, b = (s or "0-0").split("-")
    return int(a), int(b)


def box(event_id, day: str, season: str, teams, ids) -> tuple[list, list]:
    """Player rows (players who got on the floor) and team rows for one finished game."""
    s = _get("summary", event=event_id)
    comps = s["header"]["competitions"][0]["competitors"]
    info = {}
    for c in comps:
        tid, ab, name = _team(c, teams)
        info[c["team"]["id"]] = dict(TEAM_ID=tid, TEAM_ABBREVIATION=ab, TEAM_NAME=name,
                                     home=c["homeAway"] == "home", pts=int(c["score"]))
    by_tid = {v["TEAM_ID"]: v for v in info.values()}
    gid = str(event_id).zfill(10)
    prow = []
    for team in s["boxscore"]["players"]:
        me = info[team["team"]["id"]]
        opp = next(v for v in info.values() if v is not me)
        matchup = (f"{me['TEAM_ABBREVIATION']} vs. {opp['TEAM_ABBREVIATION']}" if me["home"]
                   else f"{me['TEAM_ABBREVIATION']} @ {opp['TEAM_ABBREVIATION']}")
        block = team["statistics"][0]
        lab = block["labels"]
        for a in block["athletes"]:
            st = dict(zip(lab, a.get("stats") or []))
            if a.get("didNotPlay") or not st or st.get("MIN") in (None, "", "0", "--"):
                continue
            fgm, fga = _split(st["FG"]); f3m, f3a = _split(st["3PT"]); ftm, fta = _split(st["FT"])
            nm = a["athlete"]["displayName"]
            prow.append(dict(
                SEASON_ID="2" + season[:4], PLAYER_ID=ids.get(norm(nm), 900_000_000 + int(a["athlete"]["id"])),
                PLAYER_NAME=nm, TEAM_ID=me["TEAM_ID"], TEAM_ABBREVIATION=me["TEAM_ABBREVIATION"],
                TEAM_NAME=me["TEAM_NAME"], GAME_ID=gid, GAME_DATE=day, MATCHUP=matchup,
                WL="W" if me["pts"] > opp["pts"] else "L", MIN=int(st["MIN"]), FGM=fgm, FGA=fga, FG3M=f3m, FG3A=f3a,
                FTM=ftm, FTA=fta, OREB=int(st["OREB"]), DREB=int(st["DREB"]), REB=int(st["REB"]),
                AST=int(st["AST"]), STL=int(st["STL"]), BLK=int(st["BLK"]), TOV=int(st["TO"]), PF=int(st["PF"]),
                PTS=int(st["PTS"]), PLUS_MINUS=int(str(st.get("+/-", "0")).replace("+", "") or 0), SEASON=season))
    p = pd.DataFrame(prow)
    sums = ["FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PTS"]
    t = p.groupby(["TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE", "MATCHUP", "WL",
                   "SEASON_ID", "SEASON"], as_index=False)[sums].sum()
    t["MIN"] = 240
    t["PTS"] = t.TEAM_ID.map(lambda x: by_tid[x]["pts"])
    t["PLUS_MINUS"] = t.PTS - (t.PTS.sum() - t.PTS)
    return p, t


def refresh(season: str, through: str | None = None) -> int:
    """Append every finished game after the last stored date (up to `through`, default yesterday ET)."""
    pf, tf = RAW / f"player_logs_{season}.parquet", RAW / f"team_logs_{season}.parquet"
    p, t = pd.read_parquet(pf), pd.read_parquet(tf)
    allp = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("player_logs_*.parquet"))])
    ids = (allp.assign(GAME_DATE=pd.to_datetime(allp.GAME_DATE)).sort_values("GAME_DATE")
           .assign(k=lambda d: d.PLAYER_NAME.map(norm)).drop_duplicates("k", keep="last").set_index("k").PLAYER_ID.to_dict())
    teams = _teams()
    # re-check the last two stored days too (a refresh can land mid-slate), skipping games already stored
    start = pd.to_datetime(p.GAME_DATE).max().date() - timedelta(days=1)
    have = set(zip(pd.to_datetime(t.GAME_DATE).dt.strftime("%Y-%m-%d"), t.TEAM_ID))
    end = date.fromisoformat(through) if through else (pd.Timestamp.now(ET).date() - timedelta(days=1))
    newp, newt, d = [], [], start
    while d <= end:
        day = d.isoformat()
        for e in scoreboard(day):
            if e["status"]["type"]["completed"]:
                home = next(c for c in e["competitions"][0]["competitors"] if c["homeAway"] == "home")
                if (day, _team(home, teams)[0]) in have:
                    continue
                bp, bt = box(e["id"], day, season, teams, ids)
                newp.append(bp); newt.append(bt)
        d += timedelta(days=1)
    if not newp:
        return 0
    p = pd.concat([p, *newp], ignore_index=True).drop_duplicates(["GAME_ID", "PLAYER_ID"], keep="last")
    t = pd.concat([t, *newt], ignore_index=True).drop_duplicates(["GAME_ID", "TEAM_ID"], keep="last")
    p.to_parquet(pf, index=False); t.to_parquet(tf, index=False)
    return len(newt)


if __name__ == "__main__":
    from predict_today import current_season
    print(f"added {refresh(current_season())} team-games")
