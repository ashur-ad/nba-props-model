"""How long a cloud job should wait before starting its next run.

GitHub's scheduler skips most runs on small repos, so each workflow ends by
waiting this long and then starting itself again (cron stays on as a backup).

  python src/chain_wait.py daily   # until the next :00 or :30 between 6:00 and 23:30 ET
  python src/chain_wait.py lines   # until 3 hours before the next tip (0 if a game is in that window)
Prints whole seconds, capped at 5 hours so a run never hits GitHub's 6-hour limit.
"""
import sys
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
CAP = 5 * 3600


def daily(now=None):
    now = (now or datetime.now(timezone.utc)).astimezone(ET)
    nxt = now.replace(second=0, microsecond=0) + timedelta(minutes=30 - now.minute % 30)
    if nxt.hour < 6:  # overnight (including just past 23:30): wait for 6 AM
        nxt = nxt.replace(hour=6, minute=0)
    return max(0, int((nxt - now).total_seconds()))


def lines():
    import requests
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from pull_odds import api_key
    r = requests.get("https://api.the-odds-api.com/v4/sports/basketball_nba/events",
                     params={"apiKey": api_key()}, timeout=30)  # free call
    now = datetime.now(timezone.utc)
    tips = [datetime.fromisoformat(e["commence_time"].replace("Z", "+00:00")) for e in r.json()]
    tips = [t for t in tips if t > now]
    if not tips:
        return CAP
    return max(0, int((min(tips) - timedelta(hours=3) - now).total_seconds()))


if __name__ == "__main__":
    print(min(CAP, daily() if sys.argv[1] == "daily" else lines()))
