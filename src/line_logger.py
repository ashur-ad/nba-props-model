"""Log pick'em app lines next to sharp sportsbook lines, fast enough to see lag.

One call to The Odds API (1 credit per market, 10 books counted as one region)
returns PrizePicks, Underdog and the sportsbooks together. Regular polls ask for the four
single stats plus the four combos (PRA, P+R, P+A, R+A: 8 credits); the one-minute bursts ask
for the single stats only (4 credits), since lag is only studied there. For each game in the
3 hours before tip it polls every 10 minutes (5 in the last half hour), and
switches a game to every minute for 10 minutes when:
  * a sharp book moves a single-stat line by 1+ or adds/pulls a player, or
  * a new official injury report changes someone's status in that game.

Only changes are stored (data/lines/changes_DAY.parquet) plus a log of every poll
(data/lines/polls_DAY.parquet). For the v2 pick rules it also keeps each game's sharp
spread and total every 30 minutes (games_DAY.parquet, 2 credits for all games) and
every official injury report it reads (injury_DAY.parquet). Odds data is never published; in the cloud it is
encrypted before it's saved (see .github/workflows/lines.yml).

See docs/lag_study_plan.md for what this data is for.

Usage:
  python src/line_logger.py run --minutes 40     # poll until 40 minutes have passed
  python src/line_logger.py once                 # one poll of every game in the window
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from market import norm  # noqa: E402
from pull_odds import api_key  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "lines"
ET = ZoneInfo("America/New_York")
API = "https://api.the-odds-api.com/v4/sports/basketball_nba"
APPS = ["prizepicks", "underdog"]          # the apps the pre-registered study tests (docs/lag_study_plan.md)
MORE_APPS = ["pick6", "dabble_us_dfs", "parlayplay"]   # board only (added 2026-12-07; Sleeper and Betr aren't in
                                                       # The Odds API)
BOARD_APPS = APPS + MORE_APPS
SHARP = ["pinnacle", "betonlineag", "fanduel", "draftkings"]
BOOKS = BOARD_APPS + SHARP + ["betmgm"]      # 10 books = 1 region of cost
SINGLE_MARKETS = {"player_points": "PTS", "player_rebounds": "REB", "player_assists": "AST", "player_threes": "FG3M"}
COMBO_MARKETS = {"player_points_rebounds_assists": "PRA", "player_points_rebounds": "PR",
                 "player_points_assists": "PA", "player_rebounds_assists": "RA"}   # combo arm, lag_study_plan.md
MARKETS = {**SINGLE_MARKETS, **COMBO_MARKETS}
SINGLE_STATS = set(SINGLE_MARKETS.values())
WINDOW_H = 3            # start polling this many hours before tip
BASE_MIN, LATE_MIN = 10, 5
BURST_MIN, BURST_LEN = 1, 10
DAILY_CAP = int(os.environ.get("LINES_DAILY_CAP", 2500))   # credits per ET day
FLOOR = int(os.environ.get("LINES_FLOOR", 5000))           # never go below this many credits left
KEY = ["event_id", "book", "stat", "player"]
GAME_BOOKS = ["pinnacle", "fanduel", "draftkings", "betonlineag"]
GAMES_MIN = 30          # how often to refresh spreads and totals


def save(df, f):
    """Write a parquet atomically, so the cloud job's every-5-minute save never packs a half-written file."""
    tmp = f.with_name(f.name + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, f)


def now_utc():
    return datetime.now(timezone.utc)


def et_day(ts=None):
    return (ts or now_utc()).astimezone(ET).strftime("%Y-%m-%d")


class Store:
    """Today's change log, last known state per prop, and the poll log."""

    def __init__(self, day):
        self.day = day
        self.cf, self.pf = OUT / f"changes_{day}.parquet", OUT / f"polls_{day}.parquet"
        self.changes = pd.read_parquet(self.cf) if self.cf.exists() else pd.DataFrame()
        self.polls = pd.read_parquet(self.pf) if self.pf.exists() else pd.DataFrame()
        self.new_changes, self.new_polls = [], []
        self.state = {}
        if len(self.changes):
            last = self.changes.sort_values("polled_at").groupby(KEY).tail(1)
            for r in last.itertuples(index=False):
                self.state[(r.event_id, r.book, r.stat, r.player)] = (r.line, r.over, r.under)

    def credits_today(self):
        old = int(self.polls.credits.sum()) if len(self.polls) else 0
        return old + sum(p["credits"] for p in self.new_polls)

    def append(self, kind, df):
        """Add rows to games_DAY / injury_DAY (small files, rewritten whole)."""
        if df is None or df.empty:
            return
        f = OUT / f"{kind}_{self.day}.parquet"
        old = pd.read_parquet(f) if f.exists() else None
        OUT.mkdir(parents=True, exist_ok=True)
        save(pd.concat([old, df], ignore_index=True), f)

    def flush(self):
        OUT.mkdir(parents=True, exist_ok=True)
        if self.new_changes:
            self.changes = pd.concat([self.changes, pd.DataFrame(self.new_changes)], ignore_index=True)
            save(self.changes, self.cf)
            self.new_changes = []
        if self.new_polls:
            self.polls = pd.concat([self.polls, pd.DataFrame(self.new_polls)], ignore_index=True)
            save(self.polls, self.pf)
            self.new_polls = []


def parse(js, polled_at):
    """Rows of (book, stat, player, line, over, under, book_update) from one event response."""
    rows = {}
    for bk in js.get("bookmakers", []):
        for mk in bk.get("markets", []):
            stat = MARKETS.get(mk["key"])
            for o in mk.get("outcomes", []):
                k = (bk["key"], stat, norm(o.get("description", "")), o.get("point"))
                r = rows.setdefault(k, dict(book=bk["key"], stat=stat, player=k[2], line=o.get("point"),
                                            over=np.nan, under=np.nan, book_update=mk.get("last_update")))
                r["over" if o["name"] == "Over" else "under"] = o.get("price")
    out = pd.DataFrame(rows.values())
    if len(out):
        # a book can list a player at several lines (alternates); keep the one closest to even money
        out["gap"] = (out.over.fillna(-110).abs() - out.under.fillna(-110).abs()).abs()
        out = out.sort_values("gap").drop_duplicates(["book", "stat", "player"]).drop(columns="gap")
    return out


def record(store, ev, df, polled_at, stats=None):
    """Store changes vs last known state. Returns True if a sharp book moved a single-stat line 1+ or
    added/pulled a player. stats: the stat codes this poll asked for (default all), so a burst poll
    without combos doesn't read as every combo being pulled."""
    stats = set(MARKETS.values()) if stats is None else set(stats)
    eid, trigger = ev["id"], False
    seen = set()
    for r in df.itertuples(index=False):
        k = (eid, r.book, r.stat, r.player)
        seen.add(k)
        cur = (r.line, r.over, r.under)
        prev = store.state.get(k)
        if prev is None or any(not (a == b or (pd.isna(a) and pd.isna(b))) for a, b in zip(prev, cur)):
            # a sharp book moving 1+ or re-posting a pulled player counts as news (a first sighting doesn't)
            if r.book in SHARP and r.stat in SINGLE_STATS and prev is not None and r.line is not None and (
                    pd.isna(prev[0]) or abs(r.line - prev[0]) >= 1):
                trigger = True
            store.state[k] = cur
            store.new_changes.append(dict(polled_at=polled_at, event_id=eid, commence=ev["commence_time"],
                                          home=ev["home_team"], away=ev["away_team"], book=r.book, stat=r.stat,
                                          player=r.player, line=r.line, over=r.over, under=r.under,
                                          book_update=r.book_update))
    # props that vanished since last poll (player pulled or line taken down)
    for k, prev in list(store.state.items()):
        if k[0] == eid and k[2] in stats and k not in seen and not pd.isna(prev[0]):
            if k[1] in SHARP and k[2] in SINGLE_STATS:
                trigger = True
            store.state[k] = (np.nan, np.nan, np.nan)
            store.new_changes.append(dict(polled_at=polled_at, event_id=eid, commence=ev["commence_time"],
                                          home=ev["home_team"], away=ev["away_team"], book=k[1], stat=k[2],
                                          player=k[3], line=np.nan, over=np.nan, under=np.nan, book_update=None))
    return trigger


class InjuryWatch:
    """Notice new official injury reports and which games had a status change."""

    def __init__(self):
        self.last_slot, self.prev = None, None
        self.new_reports = []  # parsed reports not yet saved

    def check(self, events):
        import injury_reports as IR
        t = now_utc().astimezone(ET)
        slot = t.replace(minute=t.minute - t.minute % 15, second=0, microsecond=0)
        hot = set()
        for s in (slot - timedelta(minutes=15), slot):
            if self.last_slot is not None and s <= self.last_slot:
                continue
            try:
                p = IR.download(s.date(), s.hour, s.minute)
            except Exception:
                p = None
            if p is None:
                continue
            rep = IR.parse(p)
            self.last_slot = s
            self.new_reports.append(rep)
            cur = rep.set_index(["Team", "PlayerName"]).CurrentStatus.to_dict()
            if self.prev is not None:
                changed = {team for (team, pl), st in cur.items() if self.prev.get((team, pl)) != st}
                changed |= {team for (team, pl) in self.prev if (team, pl) not in cur}
                for e in events:
                    teams = {e["home_team"].replace(" ", ""), e["away_team"].replace(" ", "")}
                    teams |= {x.replace("LosAngelesClippers", "LAClippers") for x in teams}
                    if teams & changed:
                        hot.add(e["id"])
            self.prev = cur
        return hot


def game_lines(key, polled_at):
    """Sharp spread (home team) and total for every game: one call, 2 credits."""
    r = requests.get(f"{API}/odds", timeout=30, params={
        "apiKey": key, "bookmakers": ",".join(GAME_BOOKS), "markets": "spreads,totals", "oddsFormat": "american"})
    cost = int(r.headers.get("x-requests-last", 0) or 0)
    rows = []
    if r.status_code == 200:
        for e in r.json():
            for bk in e.get("bookmakers", []):
                row = dict(polled_at=polled_at, event_id=e["id"], book=bk["key"], spread_home=np.nan, total=np.nan)
                for mk in bk.get("markets", []):
                    for o in mk.get("outcomes", []):
                        if mk["key"] == "spreads" and o["name"] == e["home_team"]:
                            row["spread_home"] = o.get("point")
                        if mk["key"] == "totals" and o["name"] == "Over":
                            row["total"] = o.get("point")
                rows.append(row)
    return pd.DataFrame(rows), cost, r.status_code == 200


def run(minutes: float, once: bool = False):
    key = api_key()
    start = time.monotonic()
    store = Store(et_day())
    next_poll, burst_until, reason = {}, {}, {}
    watch = InjuryWatch()
    events, events_at = [], 0.0
    left, games_at = None, None
    print(f"logger start {now_utc():%H:%M}Z, credits used today {store.credits_today()}", flush=True)
    while True:
        tick = time.monotonic()
        if time.monotonic() - events_at > 600 or not events:
            r = requests.get(f"{API}/events", params={"apiKey": key}, timeout=30)  # free
            events, events_at = (r.json() if r.status_code == 200 else []), time.monotonic()
        t = now_utc()
        live = []
        for e in events:
            tip = datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00"))
            if timedelta(0) < tip - t <= timedelta(hours=WINDOW_H):
                live.append((e, tip))
        if not live and once:
            print("no games in the window", flush=True)
            break
        try:
            for eid in watch.check([e for e, _ in live]):
                burst_until[eid] = t + timedelta(minutes=BURST_LEN)
                next_poll[eid] = t
                reason[eid] = "injury"
                print(f"  injury report change -> burst {eid[:8]}", flush=True)
        except Exception as exc:
            print(f"  injury check skipped: {exc!r}", flush=True)
        for rep in watch.new_reports:
            store.append("injury", rep)
        watch.new_reports = []
        used = store.credits_today()
        if live and (games_at is None or t - games_at >= timedelta(minutes=GAMES_MIN)) and used < DAILY_CAP:
            gl, cost, ok = game_lines(key, t)
            store.append("games", gl)
            store.new_polls.append(dict(polled_at=t, event_id="games", reason="games", credits=cost, ok=ok, books=""))
            used += cost
            games_at = t
        polled = False
        for e, tip in live:
            eid = e["id"]
            if not once and next_poll.get(eid, t) > t:
                continue
            if used >= DAILY_CAP * 1.3 or (left is not None and left < FLOOR):
                break
            why = reason.pop(eid, "burst" if burst_until.get(eid, t) > t else "base")
            mk = SINGLE_MARKETS if why == "burst" else MARKETS
            r = requests.get(f"{API}/events/{eid}/odds", timeout=30, params={
                "apiKey": key, "bookmakers": ",".join(BOOKS), "markets": ",".join(mk), "oddsFormat": "american"})
            cost = int(r.headers.get("x-requests-last", 0) or 0)
            left = int(r.headers.get("x-requests-remaining", 0) or 0)
            polled_at = now_utc()
            if r.status_code != 200:
                print(f"  HTTP {r.status_code} for {e['away_team']} @ {e['home_team']}", flush=True)
                store.new_polls.append(dict(polled_at=polled_at, event_id=eid, reason=why, credits=cost, ok=False, books=""))
                next_poll[eid] = t + timedelta(minutes=BASE_MIN)
                continue
            js = r.json()
            polled = True
            df = parse(js, polled_at)
            moved = record(store, e, df, polled_at, mk.values())
            store.new_polls.append(dict(polled_at=polled_at, event_id=eid, reason=why, credits=cost, ok=True,
                                        books=",".join(sorted(df.book.unique())) if len(df) else ""))
            used += cost
            if moved and used < DAILY_CAP and burst_until.get(eid, t) <= t:
                burst_until[eid] = t + timedelta(minutes=BURST_LEN)
                print(f"  sharp move -> burst {e['away_team']} @ {e['home_team']}", flush=True)
            if burst_until.get(eid, t) > t and used < DAILY_CAP:
                gap = BURST_MIN
            else:
                gap = LATE_MIN if tip - t <= timedelta(minutes=30) else BASE_MIN
            next_poll[eid] = t + timedelta(minutes=gap)
        store.flush()
        if polled:
            try:
                import alerts
                n = alerts.check(store.day)
                if n:
                    print(f"  sent {n} phone alert(s)", flush=True)
            except Exception as exc:  # an alert problem must never stop the logging
                print(f"  alerts skipped: {exc!r}", flush=True)
        if once or time.monotonic() - start > 60 * minutes:
            break
        if store.credits_today() >= DAILY_CAP * 1.3:
            print("daily credit cap reached", flush=True)
            break
        if et_day() != store.day:
            store = Store(et_day())
        time.sleep(max(5, 60 - (time.monotonic() - tick)))
    store.flush()
    status = dict(last_run=now_utc().isoformat(timespec="seconds"), credits_today=store.credits_today(),
                  credits_left=left, changes_today=len(store.changes), polls_today=len(store.polls))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "status.json").write_text(json.dumps(status, indent=1))
    print(f"logger done: {status}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["run", "once"])
    ap.add_argument("--minutes", type=float, default=40)
    a = ap.parse_args()
    run(a.minutes, once=a.mode == "once")
