"""Download historical NBA player prop lines from The Odds API.

Cost model (their docs): historical event odds cost 10 credits per market per
region per event; historical event lists cost 1 credit. With 3 markets and the
"us" region that is 30 credits per game per snapshot.

Snapshots per game:
  close: 5 minutes before tip (the number the market settled on)
  open:  10:00 AM ET on game day (optional; doubles the cost)

The key is read from nba-props-model/.env (ODDS_API_KEY=...). It is never
printed or written anywhere else.

Usage:
  .venv/bin/python src/pull_odds.py estimate 2024-10-22 2026-04-12 --snapshots close
  .venv/bin/python src/pull_odds.py pull     2024-10-22 2026-04-12 --snapshots close
  .venv/bin/python src/pull_odds.py parse
Every response is cached on disk, so a rerun never pays twice for the same call.
The pull stops if remaining credits would drop below --floor (default 2000).
"""
import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "odds" / "raw"
OUT = ROOT / "data" / "odds" / "props.parquet"
BASE = "https://api.the-odds-api.com/v4/historical/sports/basketball_nba"
MARKETS = ["player_points", "player_rebounds", "player_assists"]
REGION = "us"
ET = ZoneInfo("America/New_York")
COST_PER_EVENT = 10 * len(MARKETS)


def api_key() -> str:
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("ODDS_API_KEY="):
                return line.split("=", 1)[1].strip()
    if os.environ.get("ODDS_API_KEY"):
        return os.environ["ODDS_API_KEY"]
    sys.exit("No key found. Put ODDS_API_KEY=your_key in nba-props-model/.env")


def iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Client:
    def __init__(self, floor: int):
        self.key, self.floor, self.remaining, self.used_now = api_key(), floor, None, 0

    def get(self, url: str, params: dict, cache: Path):
        if cache.exists():
            return json.loads(cache.read_text())
        if self.remaining is not None and self.remaining - COST_PER_EVENT < self.floor:
            raise SystemExit(f"Stopping: {self.remaining} credits left (floor {self.floor}).")
        for attempt in range(3):
            r = requests.get(url, params={**params, "apiKey": self.key}, timeout=30)
            if r.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            break
        self.remaining = int(r.headers.get("x-requests-remaining", self.remaining or 0))
        self.used_now += int(r.headers.get("x-requests-last", 0))
        if r.status_code != 200:
            # don't echo the URL: it contains the key
            print(f"  HTTP {r.status_code}: {r.text[:200]}")
            return None
        data = r.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        return data


def game_days(start: date, end: date):
    """Days with NBA games, taken from the cached team logs (free)."""
    t = pd.concat(pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("team_logs_*.parquet"))
    d = pd.to_datetime(t.GAME_DATE).dt.date
    return sorted(x for x in set(d) if start <= x <= end)


def estimate(days, snapshots):
    t = pd.concat(pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("team_logs_*.parquet"))
    t["d"] = pd.to_datetime(t.GAME_DATE).dt.date
    games = t[t.d.isin(set(days))].GAME_ID.nunique()
    credits = len(days) + games * COST_PER_EVENT * len(snapshots)
    print(f"{len(days)} game days, {games} games, snapshots={snapshots}: ~{credits:,} credits")
    return credits


def pull(days, snapshots, floor):
    c = Client(floor)
    for d in days:
        # list the day's events as of noon ET (1 credit)
        noon = datetime(d.year, d.month, d.day, 12, tzinfo=ET)
        ev = c.get(f"{BASE}/events", {"date": iso(noon)}, RAW / "events" / f"{d}.json")
        if not ev:
            continue
        events = [e for e in ev.get("data", [])
                  if datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")).astimezone(ET).date() == d]
        for e in events:
            tip = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            when = {"close": tip - timedelta(minutes=5),
                    "open": datetime(d.year, d.month, d.day, 10, tzinfo=ET)}
            for snap in snapshots:
                c.get(f"{BASE}/events/{e['id']}/odds",
                      {"date": iso(when[snap]), "regions": REGION, "markets": ",".join(MARKETS),
                       "oddsFormat": "american"},
                      RAW / snap / f"{d}_{e['id']}.json")
        print(f"{d}: {len(events)} games | credits used this run {c.used_now:,} | remaining {c.remaining}")


def parse():
    rows = []
    for snap_dir in (RAW / "close", RAW / "open"):
        for f in sorted(snap_dir.glob("*.json")):
            j = json.loads(f.read_text())
            ev = j.get("data") or {}
            for bk in ev.get("bookmakers", []):
                for mk in bk.get("markets", []):
                    for o in mk.get("outcomes", []):
                        rows.append({
                            "snapshot": snap_dir.name, "snapshot_ts": j.get("timestamp"),
                            "event_id": ev.get("id"), "commence_time": ev.get("commence_time"),
                            "home": ev.get("home_team"), "away": ev.get("away_team"),
                            "book": bk["key"], "market": mk["key"], "book_update": mk.get("last_update"),
                            "player": o.get("description"), "side": o.get("name"),
                            "line": o.get("point"), "price": o.get("price"),
                        })
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT, index=False)
    print(f"{len(df):,} prices, {df.event_id.nunique() if len(df) else 0} games -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["estimate", "pull", "parse"])
    ap.add_argument("start", nargs="?")
    ap.add_argument("end", nargs="?")
    ap.add_argument("--snapshots", default="close", help="close, open, or close,open")
    ap.add_argument("--floor", type=int, default=2000)
    a = ap.parse_args()
    if a.cmd == "parse":
        parse()
    else:
        days = game_days(date.fromisoformat(a.start), date.fromisoformat(a.end))
        snaps = a.snapshots.split(",")
        estimate(days, snaps)
        if a.cmd == "pull":
            pull(days, snaps, a.floor)
