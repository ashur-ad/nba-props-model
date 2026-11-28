"""One scheduler tick. The Mac runs this every 30 minutes (see install_schedule.sh).

Each tick:
  1. Once a day (after 6 AM ET): refresh box scores, then grade yesterday's forecasts.
  2. If any game tips off in the next 75 minutes and hasn't been forecast yet:
     save the latest injury reports, then run the model and pull that game's lines.
So each game is forecast once, roughly an hour before tip, using the freshest
public information. Everything is logged to data/auto.log.
"""
import json
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ET = ZoneInfo("America/New_York")
STATUS = ROOT / "data" / "status.json"


def log(msg):
    line = f"{datetime.now(ET):%Y-%m-%d %H:%M} ET  {msg}"
    print(line)
    with open(ROOT / "data" / "auto.log", "a") as f:
        f.write(line + "\n")


def status():
    return json.loads(STATUS.read_text()) if STATUS.exists() else {}


def tick():
    import predict_today as P
    now = datetime.now(ET)
    today = now.strftime("%Y-%m-%d")

    if status().get("gamelogs_refreshed") != today and now.hour >= 6:
        import pull_gamelogs
        import settle
        pull_gamelogs.main([P.current_season(now)])
        P.save_status(gamelogs_refreshed=today)
        log("refreshed box scores")
        try:
            settle.run()
            log("graded past forecasts")
        except FileNotFoundError:
            log("nothing to grade yet")

    games = P.schedule(today)
    soon = games[(games.TIP > now) & (games.TIP <= now + P.pd.Timedelta(minutes=75))]
    soon = soon[~soon.GAME_ID.isin(P.already_logged(today))]
    if soon.empty:
        P.save_status(last_check_et=now.strftime("%Y-%m-%d %H:%M"))
        return
    import injury_reports
    slots = [(h, m) for h in range(24) for m in (0, 15, 30, 45) if (h, m) <= (now.hour, now.minute)]
    injury_reports.collect([now.date()], slots)
    proj = P.run(within=75, skip_done=True, quiet=True)
    n = 0 if proj is None else int(proj.line.notna().sum())
    log(f"forecast {len(soon)} game(s); {n} props had lines")


if __name__ == "__main__":
    try:
        tick()
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        raise
