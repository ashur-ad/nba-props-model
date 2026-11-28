"""Grade logged forecasts once the games are played.

  .venv/bin/python src/pull_gamelogs.py 2026-27 && .venv/bin/python src/settle.py

Uses the last forecast logged before tip for each player/stat, then scores the
model and the market on the same props (Brier score, lower is better) and
shows how the model's leans would have done as paper bets.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def run():
    log = pd.read_csv(ROOT / "forecasts" / "forecast_log.csv", dtype={"GAME_ID": str})
    log["GAME_ID"] = log.GAME_ID.str.zfill(10)
    log = log[log.line.notna()] if "line" in log else log.iloc[0:0]
    log = log.sort_values("generated_at_et").drop_duplicates(["GAME_ID", "PLAYER", "STAT"], keep="last")
    box = pd.concat(pd.read_parquet(f) for f in (ROOT / "data" / "raw").glob("player_logs_*.parquet"))
    box = box.melt(id_vars=["GAME_ID", "PLAYER_NAME"], value_vars=["PTS", "REB", "AST"], var_name="STAT", value_name="actual")
    d = log.merge(box, left_on=["GAME_ID", "PLAYER", "STAT"], right_on=["GAME_ID", "PLAYER_NAME", "STAT"])
    d = d[d.actual != d.line]
    if d.empty:
        print("Nothing to settle yet (games not played, or box scores not refreshed).")
        return
    y = (d.actual > d.line).astype(float)
    d = d.assign(went_over=y, model_right=((d.gap > 0) == (y == 1)))
    d.drop(columns=["PLAYER_NAME"]).to_csv(ROOT / "forecasts" / "settled.csv", index=False)
    print(f"Settled {len(d)} props from {d.generated_at_et.str[:10].nunique()} day(s)")
    print(f"Brier  model {np.mean((d.model_p_over - y) ** 2):.4f}   market {np.mean((d.market_p_over - y) ** 2):.4f}")
    big = d[d.gap.abs() >= 0.08]
    if len(big):
        right = ((big.gap > 0) == (big.actual > big.line)).mean()
        print(f"Model disagreed by 8+ points on {len(big)} props; it was on the right side {right:.0%} of the time")
    print("Tiny samples are mostly noise. Judge this over hundreds of props, not one night.")


if __name__ == "__main__":
    run()
