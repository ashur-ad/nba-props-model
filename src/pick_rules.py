"""v2 pick rules: the game context the v1 stale-line picks ignored.

Written down in docs/lag_study_plan.md ("v2 rules") before testing them:
  1. sharp books only (the model just shifts across at most a 1-point line gap)
  2. Pinnacle plus one more sharp book must post the prop
  3. a rotation teammate Out/Doubtful -> no unders unless the player averages 32+ minutes;
     the player himself Questionable/Doubtful -> no pick
  4. sharp spread 10+ -> no unders on bench players (<24 min), no overs on starters (30+ min)
  5. at most 2 picks per game (applied by the caller, earliest first)

Combo arm (PRA, PR, PA, RA; "Combo arm" in the plan doc): the same rules, except rule 2 becomes
  2c. FanDuel and DraftKings must both post it (Pinnacle doesn't post the two-stat combos)
and its 2-per-game cap is counted apart from v2's.

Context is always "as of" the pick time: the last injury report and spread posted before it.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from line_logger import ET, OUT
from market import norm

ROOT = Path(__file__).resolve().parents[1]
THRESH = 0.55
MAX_SHIFT = 1.0
PER_GAME = 2
BLOWOUT = 10
ROTATION_MIN, STAR_MIN, BENCH_MIN, STARTER_MIN = 20, 32, 24, 30
OUT_STATUSES = {"Out", "Doubtful"}
SHAKY_STATUSES = {"Questionable", "Doubtful"}


def squash(s):
    return re.sub(r"[^a-z]", "", str(s).lower())


def injury_key(name):
    """'LivelyII,Dereck' -> 'derecklively' (matches squash(norm('Dereck Lively II')))."""
    last, _, first = str(name).partition(",")
    last = re.sub(r"(Jr|Sr|II|III|IV)\.?$", "", last.strip())
    return squash(first + last)


class Context:
    """Minutes, injury reports and spreads, each looked up as of a moment in time."""

    def __init__(self):
        logs = pd.concat([pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("player_logs_*.parquet")])
        logs["key"] = logs.PLAYER_NAME.map(lambda n: squash(norm(n)))
        logs["d"] = pd.to_datetime(logs.GAME_DATE)
        logs = logs.sort_values("d")
        # average minutes over the 10 games before each date (what was known going in)
        logs["min_avg"] = logs.groupby("key").MIN.transform(lambda m: m.rolling(10, min_periods=3).mean())
        logs["team"] = logs.TEAM_NAME.map(squash)
        self.logs = logs[["key", "d", "min_avg", "team"]]

        frames = []
        main = ROOT / "data" / "injury_reports" / "injury_reports.parquet"
        if main.exists():
            frames.append(pd.read_parquet(main, columns=["report_ts", "Team", "PlayerName", "CurrentStatus"]))
        frames += [pd.read_parquet(f, columns=["report_ts", "Team", "PlayerName", "CurrentStatus"])
                   for f in OUT.glob("injury_*.parquet")]
        inj = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
            columns=["report_ts", "Team", "PlayerName", "CurrentStatus"])
        inj["report_ts"] = pd.to_datetime(inj.report_ts, utc=True)
        inj["team"] = inj.Team.map(squash)
        inj["key"] = inj.PlayerName.map(injury_key)
        self.inj = inj.drop_duplicates(["report_ts", "team", "key"], keep="last")
        self.report_times = pd.DatetimeIndex(self.inj.report_ts.unique()).sort_values()

        games = [pd.read_parquet(f) for f in OUT.glob("games_*.parquet")]
        self.games = pd.concat(games, ignore_index=True) if games else pd.DataFrame(
            columns=["polled_at", "event_id", "spread_home"])
        self.games["polled_at"] = pd.to_datetime(self.games.polled_at, utc=True)
        self._players, self._reports = {}, {}

    def player(self, key, day):
        """(team, average minutes) from games before `day`."""
        if (key, day) in self._players:
            return self._players[(key, day)]
        self._players[(key, day)] = out = self._player(key, day)
        return out

    def _player(self, key, day):
        g = self.logs[(self.logs.key == key) & (self.logs.d < pd.Timestamp(day))]
        if g.empty:
            return None, np.nan
        last = g.iloc[-1]
        return last.team, last.min_avg

    def report(self, t):
        """The last official injury report posted at or before t."""
        i = int(self.report_times.searchsorted(pd.Timestamp(t).tz_convert("UTC"), side="right"))
        if i not in self._reports:
            self._reports[i] = (self.inj.iloc[0:0] if i == 0
                                else self.inj[self.inj.report_ts == self.report_times[i - 1]])
        return self._reports[i]

    def spread(self, event_id, t):
        g = self.games[(self.games.event_id == event_id) & (self.games.polled_at <= t)]
        if g.empty:
            return np.nan
        return g[g.polled_at == g.polled_at.max()].spread_home.median()


def check(ctx, player, day, t, event_id, side, how, shift, sharp_books, combo=False):
    """Reasons a candidate fails the v2 rules (empty list = it passes rules 2-4).
    combo=True applies the combo arm's rule 2c in place of rule 2."""
    why = []
    books = set(sharp_books)
    if combo:
        if not {"fanduel", "draftkings"} <= books:
            why.append("needs FanDuel + DraftKings")
    elif "pinnacle" not in books or len(books) < 2:
        why.append("needs Pinnacle + another sharp book")
    if how == "shifted" and shift > MAX_SHIFT:
        why.append(f"app line {shift:g} pts from the sharp books")
    key = squash(player)
    team, mins = ctx.player(key, day)
    rep = ctx.report(t)
    me = rep[rep.key == key]
    if len(me) and me.CurrentStatus.iloc[0] in SHAKY_STATUSES:
        why.append(f"he's {me.CurrentStatus.iloc[0].lower()}")
    if team is not None and side == "under" and not (mins >= STAR_MIN):
        outs = rep[(rep.team == team) & rep.CurrentStatus.isin(OUT_STATUSES) & (rep.key != key)]
        for k in outs.key:
            _, m = ctx.player(k, day)
            if m >= ROTATION_MIN:
                why.append("a rotation teammate is out, so his minutes may go up")
                break
    sp = ctx.spread(event_id, t)
    if not np.isnan(sp) and abs(sp) >= BLOWOUT and not np.isnan(mins):
        if side == "under" and mins < BENCH_MIN:
            why.append(f"blowout risk (spread {abs(sp):g}): bench minutes may go up")
        if side == "over" and mins >= STARTER_MIN:
            why.append(f"blowout risk (spread {abs(sp):g}): starters may sit")
    return why
