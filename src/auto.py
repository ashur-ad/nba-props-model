"""One scheduler tick. Runs every 30 minutes, either on the Mac (install_schedule.sh)
or on GitHub's servers (.github/workflows/daily.yml, with CLOUD=1).

Each tick:
  1. Once a day (after 6 AM ET): add yesterday's box scores, then grade past forecasts.
  2. Once a day: an early look at every game on today's slate (projections only, no
     odds credits), so the dashboard shows the whole day from the morning on.
  3. For each game tipping in the next 75 minutes (90 on the cloud, whose timer runs
     late sometimes) that hasn't had its pre-tip run: save the latest injury reports,
     run the model and, on the Mac, pull that game's sportsbook lines.
  4. On the cloud: publish the model's projections (never the odds) to the public demo.
Everything is logged to data/auto.log.
"""
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
ET = ZoneInfo("America/New_York")
STATUS = ROOT / "data" / "status.json"
CLOUD = os.environ.get("CLOUD") == "1"


def log(msg):
    line = f"{datetime.now(ET):%Y-%m-%d %H:%M} ET  {msg}"
    print(line, flush=True)
    with open(ROOT / "data" / "auto.log", "a") as f:
        f.write(line + "\n")


def status():
    return json.loads(STATUS.read_text()) if STATUS.exists() else {}


def report_slots(now):
    """Injury-report slots to fetch. The Mac keeps every PDF; the cloud only needs the last hour."""
    slots = [(h, m) for h in range(24) for m in (0, 15, 30, 45) if (h, m) <= (now.hour, now.minute)]
    return slots[-4:] if CLOUD else slots


def tick():
    import injury_reports
    import predict_today as P
    now = datetime.now(ET)
    today = now.strftime("%Y-%m-%d")
    changed = False

    if status().get("gamelogs_refreshed") != today and now.hour >= 6:
        import espn
        import settle
        n = espn.refresh(P.current_season(now))
        P.save_status(gamelogs_refreshed=today)
        log(f"added box scores for {n} team-games")
        try:
            settle.run()
            log("graded past forecasts")
        except Exception as exc:
            log(f"nothing graded ({exc.__class__.__name__})")

    if status().get("preview_done") != today and now.hour >= 6:
        injury_reports.collect([now.date()], report_slots(now))
        early = P.run(no_odds=True, skip_done=True, quiet=True)
        P.save_status(preview_done=today)
        log(f"early look at today's slate: {0 if early is None else early.GAME_ID.nunique()} game(s)")
        changed = early is not None

    window = 90 if CLOUD else 75
    done = set(status().get("pretip", {}).get(today, []))
    games = P.schedule(today)
    soon = games[(games.TIP > now) & (games.TIP <= now + P.pd.Timedelta(minutes=window))]
    soon = soon[~soon.GAME_ID.isin(done | P.already_logged(today))]
    if not soon.empty:
        injury_reports.collect([now.date()], report_slots(now))
        proj = P.run(no_odds=CLOUD, within=window, quiet=True, game_ids=set(soon.GAME_ID))
        n = 0 if proj is None or "line" not in proj else int(proj.line.notna().sum())
        P.save_status(pretip={today: sorted(done | set(soon.GAME_ID))})
        log(f"forecast {len(soon)} game(s) before tip" + ("" if CLOUD else f"; {n} props had lines"))
        changed = True
    P.save_status(last_check_et=now.strftime("%Y-%m-%d %H:%M"))
    if changed and CLOUD:  # the cloud job owns the public demo; the Mac keeps its own dashboard
        publish_demo()


def publish_demo():
    """Send the model's projections (never the odds) to the public demo. A failure here never stops forecasting."""
    try:
        import export_demo
        log(export_demo.publish())
    except Exception as exc:
        log(f"demo publish failed: {exc!r}")


if __name__ == "__main__":
    try:
        tick()
    except Exception:
        log("ERROR\n" + traceback.format_exc())
        raise
