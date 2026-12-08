"""Phone alerts: after each poll, send any new pick that passes the v2 rules (combo rules for combos)
on a fixed-payout app (PrizePicks, Underdog, Pick6) right after a sharp move: the sharp books' consensus
line changed in the last 20 minutes and the app is still on the old number (pickem_board's `move`).
Ordinary lines that merely sit off the sharp books don't alert: on Dec 7 they were most of the alerts,
and the stale-line picks they resemble have hit 41% so far.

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
SAME = ["event_id", "player", "stat", "line", "side"]   # one alert per pick, whichever app has it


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
    # fixed-payout apps only: Dabble's and ParlayPlay's per-pick prices aren't verified yet (see pickem_board)
    cand = b[b.app.isin(PB.FLAT_APPS)]
    ok = PB.v2(cand)
    ok = ok[(ok.sharp_p >= R.THRESH) & (ok.move != "")]
    if len(sent):
        seen = set(map(tuple, sent[SAME].astype(str).to_numpy()))
        ok = ok[[tuple(map(str, k)) not in seen for k in ok[SAME].to_numpy()]]
    # the same pick on several apps is one alert, naming every app that has it at that line
    passing = cand[cand.why == ""]
    names = {}
    for k, a in zip(map(tuple, passing[SAME].astype(str).to_numpy()), passing.app):
        names.setdefault(k, []).append(PB.APP_NAME.get(a, a))
    return ok.assign(app_list=[", ".join(dict.fromkeys(names.get(tuple(map(str, k)), [])))
                               for k in ok[SAME].to_numpy()])


def message(r):
    side = "MORE" if r.side == "over" else "LESS"
    tip = pd.Timestamp(r.tip).tz_convert(PT).strftime("%-I:%M %p PT")
    title = f"{side} {r.line:g} {PB.STAT_WORD[r.stat]} - {r.player}"
    where = getattr(r, "app_list", PB.APP_NAME.get(r.app, r.app))
    price = "" if pd.isna(getattr(r, "app_p", float("nan"))) else f" (app's price {r.app_p:.0%})"
    at = pd.Timestamp(r.moved_at).tz_convert(PT).strftime("%-I:%M %p") if pd.notna(r.moved_at) else "just now"
    body = (f"Sharp books moved {r.move} at {at}; {where} still at {r.line:g}\n"
            f"{r.sharp_p:.0%} to hit{price} · {r.game}, tips {tip}\n"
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
            rows.append({**{k: getattr(r, k) for k in KEY}, "sharp_p": r.sharp_p, "move": r.move,
                         "sent_at": datetime.now(timezone.utc)})
    if rows:
        save(pd.concat([sent, pd.DataFrame(rows)], ignore_index=True), f)
    return len(rows)


if __name__ == "__main__":
    if sys.argv[1:] == ["test"]:
        print("sent" if send("Test alert - NBA props", "If you see this, phone alerts work.", priority="default")
              else "not sent: set NTFY_TOPIC first")
