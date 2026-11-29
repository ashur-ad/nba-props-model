"""Publish today's projections to the public demo.

Writes the model's own output (no sportsbook lines or prices, which can't be
redistributed) to a one-commit `demo-data` branch on GitHub. The demo app on
Streamlit Cloud reads that branch, so it shows the current slate without a
redeploy and without adding commits to main.

Run by auto.py after each forecast. Can also be run by hand:  python export_demo.py
"""
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ET = ZoneInfo("America/New_York")
LOG = ROOT / "forecasts" / "forecast_log.csv"
DISTS = ROOT / "data" / "dists"
BRANCH = "demo-data"
MODEL_COLS = ["generated_at_et", "GAME_ID", "TIP_ET", "MATCHUP", "PLAYER", "STATUS", "STAT",
              "proj_min", "mean", "p10", "median", "p90"]


def snapshot(day: str):
    log = pd.read_csv(LOG, dtype={"GAME_ID": str})
    log["GAME_ID"] = log.GAME_ID.str.zfill(10)
    d = log[log.generated_at_et.str.startswith(day)]
    if d.empty:
        return None
    d = d.sort_values("generated_at_et").drop_duplicates(["GAME_ID", "PLAYER", "STAT"], keep="last")
    proj = d[MODEL_COLS]
    dist = pd.read_parquet(DISTS / f"{day}.parquet")
    dist["GAME_ID"] = dist.GAME_ID.astype(str).str.zfill(10)
    dist = dist.drop_duplicates(["GAME_ID", "PLAYER", "STAT"], keep="last")
    dist = dist.merge(proj[["GAME_ID", "PLAYER", "STAT"]], on=["GAME_ID", "PLAYER", "STAT"])
    return proj, dist


def git(*args, env=None, inp=None):
    return subprocess.run(["git", *args], cwd=ROOT, env=env, input=inp, capture_output=True,
                          text=True, check=True).stdout.strip()


def publish(day: str | None = None) -> str:
    day = day or datetime.now(ET).strftime("%Y-%m-%d")
    snap = snapshot(day)
    if snap is None:
        return "nothing to publish"
    proj, dist = snap
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        proj.to_csv(tmp / "projections.csv", index=False)
        dist.to_parquet(tmp / "dists.parquet", index=False)
        (tmp / "meta.json").write_text(json.dumps({
            "day": day, "updated_et": datetime.now(ET).strftime("%Y-%m-%d %H:%M"),
            "games": int(proj.GAME_ID.nunique())}))
        # build a commit from these files with a throwaway index, so main and the working tree are untouched
        env = {**os.environ, "GIT_INDEX_FILE": str(tmp / "index")}
        for f in ("projections.csv", "dists.parquet", "meta.json"):
            sha = git("hash-object", "-w", str(tmp / f))
            git("update-index", "--add", "--cacheinfo", f"100644,{sha},{f}", env=env)
        tree = git("write-tree", env=env)
        commit = git("commit-tree", tree, "-m", f"Projections for {day}")
    git("push", "--force", "-q", "origin", f"{commit}:refs/heads/{BRANCH}")
    return f"published {proj.GAME_ID.nunique()} game(s) to the demo"


if __name__ == "__main__":
    print(publish(sys.argv[1] if len(sys.argv) > 1 else None))
