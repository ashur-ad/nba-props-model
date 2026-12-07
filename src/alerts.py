"""Phone alerts: after each poll, send any new pick that passes the v2 rules (combo rules for combos).

Notifications go through ntfy (https://ntfy.sh): install the ntfy app, subscribe to your topic, and set
NTFY_TOPIC (a long random name, since anyone who knows it can read the topic) in .env, and as the
repo secret NTFY_TOPIC for the cloud logger. Without it, alerts are skipped.

Each pick is sent once (event, app, player, stat, line, side). Sent alerts are kept in
data/lines/alerts_DAY.parquet, so they're also a record of what you were told and when.

Usage:  python src/alerts.py test     # send one test notification
"""
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pick_rules as R  # noqa: E402
import pickem_board as PB  # noqa: E402
from line_logger import OUT, save  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
PT = ZoneInfo("America/Los_Angeles")
KEY = ["event_id", "app", "player", "stat", "line", "side"]


def topic():
    t = os.environ.get("NTFY_TOPIC")
    env = ROOT / ".env"
    if not t and env.exists():
        for line in env.read_text().splitlines():
            if line.startswith("NTFY_TOPIC="):
                t = line.split("=", 1)[1].strip()
    return t or None


def send(title, body, tags="basketball", priority="high"):
    t = topic()
    if not t:
        return False
    r = requests.post(f"https://ntfy.sh/{t}", data=body.encode(), timeout=15,
                      headers={"Title": title.encode("ascii", "replace").decode(), "Priority": priority,
                               "Tags": tags})
    return r.ok


def new_picks(b, sent):
    """Rows of the board that pass the rules, clear the 55% threshold and haven't been sent yet."""
    if b.empty:
        return b
    ok = PB.v2(b)
    ok = ok[ok.sharp_p >= R.THRESH]
    if len(sent):
        seen = set(map(tuple, sent[KEY].astype(str).to_numpy()))
        ok = ok[[tuple(map(str, k)) not in seen for k in ok[KEY].to_numpy()]]
    return ok


def message(r):
    side = "MORE" if r.side == "over" else "LESS"
    tip = pd.Timestamp(r.tip).tz_convert(PT).strftime("%-I:%M %p PT")
    title = f"{side} {r.line:g} {PB.STAT_WORD[r.stat]} - {r.player}"
    body = (f"{PB.APP_NAME.get(r.app, r.app)} · {r.sharp_p:.0%} to hit · {r.game}, tips {tip}\n"
            f"Sharp books: {r.sharp_lines}\n"
            + ("Heads up: unders have lost more than they've won so far (v3 tests overs only).\n"
               if r.side == "under" else "")
            + "Lines this far off usually get fixed within minutes. Paper pick: not legal to play in CA.")
    return title, body


def check(day):
    """Send alerts for new qualifying picks. Returns how many were sent."""
    if not topic():
        return 0
    f = OUT / f"alerts_{day}.parquet"
    sent = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=KEY)
    b, _ = PB.board(R.Context())
    todo = new_picks(b, sent)
    rows = []
    for r in todo.itertuples(index=False):
        if send(*message(r)):
            rows.append({**{k: getattr(r, k) for k in KEY}, "sharp_p": r.sharp_p,
                         "sent_at": datetime.now(timezone.utc)})
    if rows:
        save(pd.concat([sent, pd.DataFrame(rows)], ignore_index=True), f)
    return len(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        print("sent" if send("Test alert - NBA props", "If you see this, phone alerts work.", priority="default")
              else "not sent: set NTFY_TOPIC first")
