"""Walk-forward backtest: refit monthly on everything before the month, predict it.

No shuffled cross-validation anywhere: a model never sees a game on or after
the dates it is predicting.

Until historical sportsbook lines are loaded, each prop gets a stand-in line:
the naive baseline's median, as a .5 line. That mimics how books post lines
near the median and lets us check calibration of over/under probabilities.

Scored against a naive baseline (Poisson around the last-10-game average):
  - CRPS: how close the whole predicted distribution is to the outcome (lower better)
  - Brier and log loss on P(over line)
  - calibration table: predicted P(over) bucket vs how often it went over
Output: reports/backtest_summary.md, reports/calibration.png, data/predictions.parquet
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as st

from model import STATS, PropModel

ROOT = Path(__file__).resolve().parents[1]
FIRST_TEST = "2024-11-01"  # first test month; one full season of history before it


def crps_samples(samples: np.ndarray, y: np.ndarray) -> np.ndarray:
    """CRPS from Monte Carlo samples: E|X - y| - 0.5 E|X - X'| (sorted-sample formula)."""
    s = np.sort(samples, axis=1)
    n = s.shape[1]
    term1 = np.abs(s - y[:, None]).mean(axis=1)
    w = 2 * np.arange(1, n + 1) - n - 1
    term2 = (s * w).sum(axis=1) / (n * n)
    return term1 - term2


def poisson_crps(mu: np.ndarray, y: np.ndarray, kmax=80) -> np.ndarray:
    k = np.arange(kmax)[None, :]
    cdf = st.poisson.cdf(k, mu[:, None])
    step = (k >= y[:, None]).astype(float)
    return ((cdf - step) ** 2).sum(axis=1)


def eligible(df):
    """Rows a sportsbook would plausibly post a line for."""
    return df[(df.PLAYED == 1) & (df.F_N_GAMES >= 5) & (df.F_MIN_EW15 >= 15)
              & df.F_MIN_EW15.notna() & df.F_PTS_L10.notna()]


def run():
    df = pd.read_parquet(ROOT / "data" / "features.parquet")
    months = pd.period_range(FIRST_TEST, df.GAME_DATE.max(), freq="M")
    preds = []
    for m in months:
        start, end = m.start_time, m.end_time
        test = eligible(df[(df.GAME_DATE >= start) & (df.GAME_DATE <= end)])
        if test.empty:
            continue
        model = PropModel().fit(df[df.GAME_DATE < start])
        for i in range(0, len(test), 4000):
            chunk = test.iloc[i:i + 4000]
            sims = model.simulate(chunk, seed=i)
            res = chunk[["GAME_ID", "GAME_DATE", "PLAYER_ID", "PLAYER_NAME", "SEASON", "MIN"]].copy()
            res["MIN_PRED"] = sims["MIN"].mean(axis=1)
            for s in STATS:
                y = chunk[s].to_numpy()
                base_mu = np.maximum(chunk[f"F_{s}_L10"].to_numpy(), 0.1)
                line = np.floor(st.poisson.median(base_mu)) + 0.5
                res[f"{s}"] = y
                res[f"{s}_LINE"] = line
                res[f"{s}_P_OVER"] = (sims[s] > line[:, None]).mean(axis=1)
                res[f"{s}_BASE_P_OVER"] = st.poisson.sf(np.floor(line), base_mu)
                res[f"{s}_MEAN"] = sims[s].mean(axis=1)
                res[f"{s}_MEDIAN"] = np.median(sims[s], axis=1)
                res[f"{s}_CRPS"] = crps_samples(sims[s].astype(float), y)
                res[f"{s}_BASE_CRPS"] = poisson_crps(base_mu, y)
            preds.append(res)
        print(f"{m}: {len(test):,} props")
    pred = pd.concat(preds, ignore_index=True)
    pred.to_parquet(ROOT / "data" / "predictions.parquet", index=False)
    report(pred)


def brier(p, y):
    return np.mean((p - y) ** 2)


def logloss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def report(pred):
    lines = ["# Backtest summary (walk-forward, refit monthly)", "",
             f"Test window: {pred.GAME_DATE.min():%Y-%m-%d} to {pred.GAME_DATE.max():%Y-%m-%d}, "
             f"{len(pred):,} player-games per stat.", "",
             "Lines are stand-ins (baseline median + 0.5) until real sportsbook lines are loaded.", "",
             "| Stat | CRPS model | CRPS baseline | Brier model | Brier baseline | Log loss model | Log loss baseline | Over rate | Mean P(over) |",
             "|---|---|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, s in zip(axes, STATS):
        y = (pred[s] > pred[f"{s}_LINE"]).astype(float).to_numpy()
        p, b = pred[f"{s}_P_OVER"].to_numpy(), pred[f"{s}_BASE_P_OVER"].to_numpy()
        lines.append(f"| {s} | {pred[f'{s}_CRPS'].mean():.3f} | {pred[f'{s}_BASE_CRPS'].mean():.3f} | "
                     f"{brier(p, y):.4f} | {brier(b, y):.4f} | {logloss(p, y):.4f} | {logloss(b, y):.4f} | "
                     f"{y.mean():.3f} | {p.mean():.3f} |")
        bins = np.linspace(0, 1, 11)
        for prob, label, color in [(p, "model", "#2b6cb0"), (b, "baseline", "#c05621")]:
            idx = np.clip(np.digitize(prob, bins) - 1, 0, 9)
            g = pd.DataFrame({"b": idx, "p": prob, "y": y}).groupby("b").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
            g = g[g.n >= 50]
            ax.plot(g.p, g.y, "o-", label=label, color=color)
        ax.plot([0, 1], [0, 1], "--", color="#888", lw=1)
        ax.set_title(f"{s}: predicted vs actual over rate")
        ax.set_xlabel("predicted P(over)"); ax.set_ylabel("actual over rate")
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "calibration.png", dpi=130)

    # calibration table for the model, points
    lines += ["", "## Calibration, points (model)", "", "| Predicted P(over) | Props | Actual over rate |", "|---|---|---|"]
    y = (pred.PTS > pred.PTS_LINE).astype(float)
    cut = pd.cut(pred.PTS_P_OVER, np.linspace(0, 1, 11))
    for k, g in y.groupby(cut, observed=True):
        if len(g) >= 50:
            lines.append(f"| {k} | {len(g):,} | {g.mean():.3f} |")
    lines += ["", "## Minutes model", "",
              f"Mean absolute error, minutes: model {np.abs(pred.MIN - pred.MIN_PRED).mean():.2f}"]
    (ROOT / "reports" / "backtest_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    run()
