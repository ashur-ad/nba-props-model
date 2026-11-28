"""Build one row per (player, team game) with features known BEFORE tip-off.

Leak rule: every rolling feature is computed on games strictly earlier than
the row's game (groupby + shift(1)). Targets (MIN, PTS, REB, AST) are the
actual outcomes of that game.

DNP rows: the league game log only lists players who got on the floor, so we
add a zero-minute row for anyone who played for the team in at least one of
its previous 10 games but is missing from this one. That lets the minutes
model learn "will he play at all".

v1 shortcut (documented on purpose): teammate absences use who actually
did not play. Most of that is public before tip via the injury report; late
scratches are a small leak that v2 removes by using report status instead.
"""
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
IR_PATH = ROOT / "data" / "injury_reports" / "injury_reports.parquet"
STATS = ["PTS", "REB", "AST"]


def load_logs(extra=None):
    """extra: optional (player_rows, team_rows) for games not played yet (stats left empty)."""
    p = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("player_logs_*.parquet"))])
    t = pd.concat([pd.read_parquet(f) for f in sorted(RAW.glob("team_logs_*.parquet"))])
    if extra is not None:
        p, t = pd.concat([p, extra[0]], ignore_index=True), pd.concat([t, extra[1]], ignore_index=True)
    for df in (p, t):
        df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    p["MIN"] = pd.to_numeric(p["MIN"], errors="coerce").fillna(0.0)
    return p, t


def team_games(t: pd.DataFrame) -> pd.DataFrame:
    """Team-level pregame context: rest, home, rolling strength and pace proxies."""
    t = t.sort_values(["TEAM_ID", "GAME_DATE"]).copy()
    t["HOME"] = t["MATCHUP"].str.contains("vs.").astype(int)
    opp = t[["GAME_ID", "TEAM_ID", "PTS", "FGA", "FTA", "OREB", "TOV", "REB", "AST"]]
    t = t.merge(opp, on="GAME_ID", suffixes=("", "_OPP"))
    t = t[t["TEAM_ID"] != t["TEAM_ID_OPP"]].rename(columns={"TEAM_ID_OPP": "OPP_ID"})
    # possessions estimate (standard box-score formula, averaged over both sides)
    poss = 0.5 * ((t.FGA + 0.44 * t.FTA - t.OREB + t.TOV) + (t.FGA_OPP + 0.44 * t.FTA_OPP - t.OREB_OPP + t.TOV_OPP))
    t["POSS"] = poss
    g = t.groupby(["TEAM_ID", "SEASON"], group_keys=False)
    ew = lambda s: s.shift(1).ewm(halflife=10, min_periods=3).mean()
    t["T_NET"] = g["PLUS_MINUS"].transform(ew)
    t["T_PACE"] = g["POSS"].transform(ew)
    # what this team's opponents have scored/rebounded/assisted against it
    for s in STATS:
        t[f"T_ALLOW_{s}"] = g[f"{s}_OPP"].transform(ew)
    t["REST_DAYS"] = g["GAME_DATE"].diff().dt.days.clip(upper=7).fillna(7)
    t["TEAM_GAME_NO"] = g.cumcount()
    keep = ["GAME_ID", "TEAM_ID", "OPP_ID", "GAME_DATE", "SEASON", "HOME", "T_NET", "T_PACE",
            "REST_DAYS", "TEAM_GAME_NO"] + [f"T_ALLOW_{s}" for s in STATS]
    tg = t[keep].copy()
    # attach opponent's pregame numbers
    o = tg[["GAME_ID", "TEAM_ID", "T_NET", "T_PACE"] + [f"T_ALLOW_{s}" for s in STATS]]
    o = o.rename(columns={"TEAM_ID": "OPP_ID", "T_NET": "O_NET", "T_PACE": "O_PACE",
                          **{f"T_ALLOW_{s}": f"O_ALLOW_{s}" for s in STATS}})
    tg = tg.merge(o, on=["GAME_ID", "OPP_ID"], how="left")
    return tg.drop(columns=[f"T_ALLOW_{s}" for s in STATS])


def add_dnp_rows(p: pd.DataFrame, tg: pd.DataFrame) -> pd.DataFrame:
    """Add MIN=0 rows for recent rotation players missing from a team game."""
    played = p[["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID"]].merge(
        tg[["GAME_ID", "TEAM_ID", "TEAM_GAME_NO", "SEASON"]], on=["GAME_ID", "TEAM_ID"])
    rows = []
    for (team, season), grp in played.groupby(["TEAM_ID", "SEASON"]):
        by_game = grp.groupby("TEAM_GAME_NO")["PLAYER_ID"].apply(set).sort_index()
        names = dict(zip(grp.PLAYER_ID, grp.PLAYER_NAME))
        games = tg[(tg.TEAM_ID == team) & (tg.SEASON == season)].set_index("TEAM_GAME_NO")["GAME_ID"]
        for n, gid in games.items():
            recent = set().union(*[by_game.get(k, set()) for k in range(max(0, n - 10), n)])
            for pid in recent - by_game.get(n, set()):
                rows.append((pid, names[pid], team, gid))
    dnp = pd.DataFrame(rows, columns=["PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "GAME_ID"])
    # drop "absences" that are really trades: player appeared for another team that day or later in a row
    other = p[["PLAYER_ID", "GAME_ID", "TEAM_ID"]].merge(tg[["GAME_ID", "TEAM_ID", "GAME_DATE"]], on=["GAME_ID", "TEAM_ID"])
    dnp = dnp.merge(tg[["GAME_ID", "TEAM_ID", "GAME_DATE"]], on=["GAME_ID", "TEAM_ID"])
    moved = dnp.merge(other, on="PLAYER_ID", suffixes=("", "_X"))
    moved = moved[(moved.TEAM_ID_X != moved.TEAM_ID) & (moved.GAME_DATE_X <= moved.GAME_DATE)
                  & (moved.GAME_DATE_X >= moved.GAME_DATE - pd.Timedelta(days=30))]
    traded = set(zip(moved.PLAYER_ID, moved.GAME_ID))
    dnp = dnp[[k not in traded for k in zip(dnp.PLAYER_ID, dnp.GAME_ID)]]
    for c in ["MIN"] + STATS:
        dnp[c] = 0.0
    dnp["PLAYED"] = 0
    p = p.assign(PLAYED=1)
    return pd.concat([p, dnp.drop(columns="GAME_DATE")], ignore_index=True)


def player_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["PLAYER_ID", "GAME_DATE", "GAME_ID"]).copy()
    g = df.groupby("PLAYER_ID", group_keys=False)
    prev = lambda col, fn: g[col].transform(lambda s: fn(s.shift(1)))

    # minutes history (DNPs count as 0 for availability, excluded for "minutes when playing")
    df["MIN_PLAYED"] = df["MIN"].where(df["PLAYED"] == 1)
    df["F_MIN_EW5"] = prev("MIN_PLAYED", lambda s: s.ewm(halflife=5, min_periods=1, ignore_na=True).mean())
    df["F_MIN_EW15"] = prev("MIN_PLAYED", lambda s: s.ewm(halflife=15, min_periods=1, ignore_na=True).mean())
    df["F_MIN_LAST"] = prev("MIN_PLAYED", lambda s: s.ffill())
    df["F_MIN_SD"] = prev("MIN_PLAYED", lambda s: s.rolling(15, min_periods=3).std())
    df["F_PLAY_RATE10"] = prev("PLAYED", lambda s: s.rolling(10, min_periods=1).mean())
    df["F_PLAYED_LAST"] = prev("PLAYED", lambda s: s)
    def dnp_streak(s):  # consecutive DNPs right before this game
        miss = (1 - s.shift(1).fillna(1)).astype(int)
        return miss.groupby((miss == 0).cumsum()).cumsum()
    df["F_DNP_STREAK"] = g["PLAYED"].transform(dnp_streak)
    df["F_N_GAMES"] = g.cumcount()
    df["F_DAYS_SINCE"] = g["GAME_DATE"].diff().dt.days.clip(upper=30)

    # per-minute production: exponentially weighted per-game stat and minutes.
    # rate = EW_stat / EW_MIN; shrinkage toward the league happens in the model.
    df["EW_MIN"] = prev("MIN", lambda x: x.ewm(halflife=20, min_periods=1).mean())
    for s in STATS:
        df[f"EW_{s}"] = prev(s, lambda x: x.ewm(halflife=20, min_periods=1).mean())
    # naive baseline input: average of the last 10 games he actually played
    # (computed on played games only; DNP rows are never priced, so they stay NaN)
    played = df[df["PLAYED"] == 1]
    for s in STATS:
        df[f"F_{s}_L10"] = played.groupby("PLAYER_ID")[s].transform(
            lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    # total career minutes we have seen before this game = strength of evidence
    df["EW_N"] = prev("MIN", lambda x: x.cumsum()).fillna(0)
    return df


def teammate_absence(df: pd.DataFrame) -> pd.DataFrame:
    """Minutes and shots of teammates who are out tonight (their recent averages)."""
    df = df.copy()
    df["MISS_MIN"] = np.where(df.PLAYED == 0, df.F_MIN_EW15.fillna(0), 0.0)
    df["MISS_PTS"] = np.where(df.PLAYED == 0, (df.EW_PTS / df.EW_MIN.replace(0, np.nan) * df.F_MIN_EW15).fillna(0), 0.0)
    # "newly out": played last game, out tonight. Long-term absences are already
    # baked into everyone's recent minutes, so the fresh ones carry the signal.
    df["MISS_NEW"] = np.where(df.F_PLAYED_LAST == 1, df.MISS_MIN, 0.0)
    cols = ["MISS_MIN", "MISS_PTS", "MISS_NEW"]
    tot = df.groupby(["GAME_ID", "TEAM_ID"])[cols].transform("sum")
    df["F_TM_OUT_MIN"] = tot["MISS_MIN"] - df["MISS_MIN"]
    df["F_TM_OUT_PTS"] = tot["MISS_PTS"] - df["MISS_PTS"]
    df["F_TM_NEW_OUT_MIN"] = tot["MISS_NEW"] - df["MISS_NEW"]
    return df.drop(columns=cols)


def _key_from_logs(name: str) -> str:
    """'Marvin Bagley III' -> 'marvinbagley'."""
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    s = re.sub(r"\s+(Jr\.?|Sr\.?|III|II|IV)$", "", s.strip())
    return re.sub(r"[^a-z]", "", s.lower())


def _key_from_report(name: str) -> str:
    """'BagleyIII,Marvin' -> 'marvinbagley' (the PDF drops spaces inside names)."""
    if "," not in str(name):
        return ""
    last, first = name.split(",", 1)
    last = re.sub(r"(Jr\.?|Sr\.?|III|II|IV)$", "", last.strip())
    s = unicodedata.normalize("NFKD", first + last).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def pretip_reports(team_names: dict, cutoff: str = "tip") -> pd.DataFrame:
    """Each team's statuses from its latest report posted before the cutoff.

    cutoff="tip": 30+ minutes before tip-off (what the closing line knew).
    cutoff="morning": 9:45 AM ET on game day (what a 10 AM opening line knew).

    team_names maps 'MiamiHeat'-style names to TEAM_ID.
    """
    ir = pd.read_parquet(IR_PATH)
    ir = ir[ir.PlayerName.str.contains(",", na=False)].copy()
    ir["TEAM_ID"] = ir.Team.map(team_names)
    tip_clock = pd.to_datetime(ir.GameDate + " " + ir.GameTime.str.slice(0, 5), format="%m/%d/%Y %I:%M",
                               errors="coerce")
    # report times are PM-heavy; GameTime is like '07:30(ET)' meaning evening unless 11 or 12
    hour = tip_clock.dt.hour
    tip_clock = tip_clock + pd.to_timedelta(np.where((hour < 11), 12, 0), unit="h")
    ir["tip"] = tip_clock.dt.tz_localize("America/New_York")
    ir["GAME_DATE"] = pd.to_datetime(ir.GameDate, format="%m/%d/%Y")
    if cutoff == "morning":
        limit = (ir.GAME_DATE + pd.Timedelta(hours=9, minutes=45)).dt.tz_localize("America/New_York")
    else:
        limit = ir.tip - pd.Timedelta(minutes=30)
    ir = ir[ir.report_ts <= limit]
    latest = ir.groupby(["GAME_DATE", "TEAM_ID"]).report_ts.transform("max")
    ir = ir[ir.report_ts == latest]
    ir["KEY"] = ir.PlayerName.map(_key_from_report)
    return ir[["GAME_DATE", "TEAM_ID", "KEY", "CurrentStatus", "report_ts", "tip"]].drop_duplicates(
        ["GAME_DATE", "TEAM_ID", "KEY"])


def injury_status(df: pd.DataFrame, logs: pd.DataFrame, cutoff: str = "tip") -> pd.DataFrame:
    """Own status and teammates' expected missing minutes from the pre-tip report.

    Status is turned into a probability of sitting using how often players with
    that status sat in seasons before the current one (no look-ahead).
    """
    if not IR_PATH.exists():
        return df
    team_names = (logs[["TEAM_ID", "TEAM_NAME"]].drop_duplicates()
                  .assign(k=lambda d: d.TEAM_NAME.str.replace(" ", "", regex=False))
                  .set_index("k").TEAM_ID.to_dict())
    rep = pretip_reports(team_names, cutoff).drop(columns=["report_ts", "tip"])
    covered = rep[["GAME_DATE", "TEAM_ID"]].drop_duplicates().assign(F_IR_COVERED=1)
    df = df.copy()
    df["KEY"] = df.PLAYER_NAME.map(_key_from_logs)
    df = df.merge(rep, on=["GAME_DATE", "TEAM_ID", "KEY"], how="left")
    df = df.merge(covered, on=["GAME_DATE", "TEAM_ID"], how="left")
    df["F_IR_COVERED"] = df.F_IR_COVERED.fillna(0).astype(int)
    df["STATUS"] = np.where(df.F_IR_COVERED == 1, df.CurrentStatus.fillna("Not listed"), "No report")

    # P(sit | status): learned from earlier seasons only; first season uses itself as a prior
    seasons = sorted(df.SEASON.unique())
    df["F_OWN_P_OUT"] = np.nan
    for i, s in enumerate(seasons):
        hist = df[df.SEASON.isin(seasons[:i] or seasons[:1]) & (df.F_IR_COVERED == 1)]
        rate = 1 - hist.groupby("STATUS").PLAYED.mean()
        m = df.SEASON == s
        df.loc[m, "F_OWN_P_OUT"] = df.loc[m, "STATUS"].map(rate)
    df["F_OWN_P_OUT"] = df.F_OWN_P_OUT.fillna(df.F_PLAY_RATE10.rsub(1))  # no report: fall back to recent availability
    df["F_OWN_QUESTIONABLE"] = df.STATUS.isin(["Questionable", "Doubtful"]).astype(int)
    df["F_OWN_LISTED"] = df.STATUS.isin(["Questionable", "Doubtful", "Probable", "Available"]).astype(int)

    exp_miss = df.F_OWN_P_OUT * df.F_MIN_EW15.fillna(0)
    exp_new = np.where(df.F_PLAYED_LAST == 1, exp_miss, 0.0)
    tmp = pd.DataFrame({"GAME_ID": df.GAME_ID, "TEAM_ID": df.TEAM_ID, "a": exp_miss, "b": exp_new})
    tot = tmp.groupby(["GAME_ID", "TEAM_ID"])[["a", "b"]].transform("sum")
    df["F_TM_OUT_MIN_IR"] = tot.a - tmp.a
    df["F_TM_NEW_OUT_MIN_IR"] = tot.b - tmp.b
    return df.drop(columns=["KEY", "CurrentStatus"])


def build(cutoff: str = "tip", extra=None) -> pd.DataFrame:
    p, t = load_logs(extra)
    tg = team_games(t)
    df = add_dnp_rows(p, tg)
    df = df.drop(columns=["GAME_DATE", "SEASON"], errors="ignore").merge(tg, on=["GAME_ID", "TEAM_ID"], how="inner")
    df = player_features(df)
    df = teammate_absence(df)
    df = injury_status(df, p, cutoff)
    df["F_B2B"] = (df["REST_DAYS"] <= 1).astype(int)
    df["F_NET_DIFF"] = df["T_NET"] - df["O_NET"]  # blowout-risk proxy until we have spreads
    df["F_ABS_NET_DIFF"] = df["F_NET_DIFF"].abs()
    df["F_PACE"] = (df["T_PACE"] + df["O_PACE"]) / 2
    return df.sort_values(["GAME_DATE", "GAME_ID", "PLAYER_ID"]).reset_index(drop=True)


if __name__ == "__main__":
    import sys
    cutoff = sys.argv[1] if len(sys.argv) > 1 else "tip"
    out = ROOT / "data" / ("features.parquet" if cutoff == "tip" else f"features_{cutoff}.parquet")
    df = build(cutoff)
    df.to_parquet(out, index=False)
    print(f"{len(df):,} rows ({(df.PLAYED == 0).sum():,} DNP rows) -> {out.relative_to(ROOT)}")
