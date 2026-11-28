"""Download and parse the official NBA injury report PDFs.

The league posts a new PDF every 15 minutes on game days at
https://ak-static.cms.nba.com/referee/injury/Injury-Report_YYYY-MM-DD_HH_MMAM.pdf
(times are US Eastern). Each saved row keeps the report timestamp, so later
we can ask "what did the public know at time T?" without leaking the future.

Usage:
  .venv/bin/python src/injury_reports.py backfill 2026-10-20 2026-11-27   # hourly snapshots
  .venv/bin/python src/injury_reports.py today                             # every 15-min slot so far
"""
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pdfplumber
import requests

ROOT = Path(__file__).resolve().parents[1]
PDF_DIR = ROOT / "data" / "injury_reports" / "pdf"
OUT = ROOT / "data" / "injury_reports" / "injury_reports.parquet"
URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_{d}_{t}.pdf"
ET = ZoneInfo("America/New_York")
HEADERS = {"User-Agent": "Mozilla/5.0 (research project)"}

COLS = ["GameDate", "GameTime", "Matchup", "Team", "PlayerName", "CurrentStatus", "Reason"]
DEFAULT_X = {"GameDate": 23, "GameTime": 120, "Matchup": 200, "Team": 264,
             "PlayerName": 425, "CurrentStatus": 586, "Reason": 666}


def slot_label(hh: int, mm: int) -> str:
    ampm = "AM" if hh < 12 else "PM"
    h12 = hh % 12 or 12
    return f"{h12:02d}_{mm:02d}{ampm}"


def download(d: date, hh: int, mm: int) -> Path | None:
    """Fetch one report. Files are always saved as YYYY-MM-DD_HH_MMAM.pdf locally.

    Before the 2025-26 season the league only posted hourly reports named
    ..._05PM.pdf; newer ones use 15-minute slots named ..._05_15PM.pdf.
    """
    label = slot_label(hh, mm)
    path = PDF_DIR / f"{d.isoformat()}_{label}.pdf"
    if path.exists():
        return path
    remote = [label] + ([label[:2] + label[5:]] if mm == 0 else [])  # legacy hourly name
    for t in remote:
        r = requests.get(URL.format(d=d.isoformat(), t=t), headers=HEADERS, timeout=30)
        if r.status_code == 200 and r.content.startswith(b"%PDF"):
            PDF_DIR.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return path
    return None


def _column_of(x0: float, xs: dict) -> str:
    """Assign a word to the column whose left edge is closest on its left."""
    best = "GameDate"
    for col in COLS:
        if x0 >= xs[col] - 6:
            best = col
    return best


def parse(path: Path) -> pd.DataFrame:
    d_str, label = path.stem.split("_", 1)
    hh, rest = int(label[:2]), label[3:]
    mm, ampm = int(rest[:2]), rest[2:]
    hh = (hh % 12) + (12 if ampm == "PM" else 0)
    report_ts = datetime.fromisoformat(d_str).replace(hour=hh, minute=mm, tzinfo=ET)

    rows = []
    ctx = {"GameDate": None, "GameTime": None, "Matchup": None, "Team": None}
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            words = page.extract_words()
            xs = dict(DEFAULT_X)
            header_top = None
            for w in words:
                if w["text"] in COLS:
                    xs[w["text"]] = w["x0"]
                    header_top = w["top"]
            # body starts just under the column header row (its height varies by page)
            cutoff = (header_top + 3) if header_top is not None else 60
            body = [w for w in words if w["top"] > cutoff and not w["text"].startswith("Page")
                    and w["text"] not in COLS]
            # group words into visual lines by their top coordinate
            lines: dict[int, list] = {}
            for w in body:
                key = round(w["top"])
                match = next((k for k in lines if abs(k - key) <= 2), key)
                lines.setdefault(match, []).append(w)
            reason_lines = []  # (top, text) for wrapped reason fragments
            player_rows = []
            for top in sorted(lines):
                cells: dict[str, list[str]] = {}
                for w in sorted(lines[top], key=lambda w: w["x0"]):
                    cells.setdefault(_column_of(w["x0"], xs), []).append(w["text"])
                for k in ctx:
                    if k in cells:
                        ctx[k] = " ".join(cells[k])
                if "PlayerName" in cells or "CurrentStatus" in cells:
                    player_rows.append({**ctx, "top": top,
                                        "PlayerName": " ".join(cells.get("PlayerName", [])),
                                        "CurrentStatus": " ".join(cells.get("CurrentStatus", [])),
                                        "Reason": [(top, " ".join(cells["Reason"]))] if "Reason" in cells else []})
                elif "Reason" in cells:
                    reason_lines.append((top, " ".join(cells["Reason"])))
            # attach wrapped reason fragments to the nearest player row
            for top, text in reason_lines:
                if player_rows:
                    nearest = min(player_rows, key=lambda r: abs(r["top"] - top))
                    if abs(nearest["top"] - top) <= 16:
                        nearest["Reason"].append((top, text))
            for r in player_rows:
                r["Reason"] = " ".join(t for _, t in sorted(r["Reason"]))
                r.pop("top")
                rows.append(r)

    df = pd.DataFrame(rows, columns=COLS)
    df.insert(0, "report_ts", report_ts)
    df["Team"] = df["Team"].str.replace(" ", "", regex=False)
    return df


def save(frames: list[pd.DataFrame]):
    if not frames:
        return 0
    new = pd.concat(frames, ignore_index=True)
    if OUT.exists():
        new = pd.concat([pd.read_parquet(OUT), new], ignore_index=True)
    new = new.drop_duplicates(subset=["report_ts", "Team", "PlayerName"], keep="last")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new.to_parquet(OUT, index=False)
    return len(new)


def collect(days, slots):
    frames, total = [], 0
    for i, d in enumerate(days):
        got = 0
        for hh, mm in slots:
            try:
                p = download(d, hh, mm)
                if p is not None:
                    frames.append(parse(p))
                    got += 1
            except Exception as exc:  # one bad PDF or network blip shouldn't sink the run
                print(f"  {d} {hh:02d}:{mm:02d} skipped: {exc!r}")
            time.sleep(0.3)
        print(f"{d}: {got} reports", flush=True)
        if (i + 1) % 10 == 0:  # save as we go so a crash loses at most 10 days
            total = save(frames)
            frames = []
    total = save(frames) or total
    print(f"saved {total:,} total rows -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "today"
    if mode == "backfill":
        start, end = date.fromisoformat(sys.argv[2]), date.fromisoformat(sys.argv[3])
        days = [start + timedelta(n) for n in range((end - start).days + 1)]
        if len(sys.argv) > 4 and sys.argv[4] == "light":
            # older seasons: a few snapshots per day is enough for "status before tip"
            slots = [(13, 0), (17, 0), (19, 0), (21, 0)]
        else:
            # hourly snapshots 11 AM - 9 PM ET plus 30-min marks before common tip times
            slots = [(h, 0) for h in range(11, 22)] + [(h, 30) for h in range(17, 21)]
        collect(days, sorted(slots))
    elif mode == "today":
        now = datetime.now(ET)
        slots = [(h, m) for h in range(0, 24) for m in (0, 15, 30, 45)
                 if (h, m) <= (now.hour, now.minute)]
        collect([now.date()], slots)
    else:
        sys.exit(__doc__)
