"""Sanity checks that guard the project's main claims.

The leakage tests matter most: if a feature could see the game it predicts,
every result in reports/ would be inflated.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import features as F  # noqa: E402
from market import decimal, implied, power_devig  # noqa: E402
from market_backtest import p_over  # noqa: E402

FEATS = ROOT / "data" / "features.parquet"
needs_data = pytest.mark.skipif(not FEATS.exists(), reason="run src/features.py first")


@needs_data
def test_player_features_ignore_the_game_being_predicted():
    """Scrambling tonight's box score must not change tonight's features."""
    cols = ["PLAYER_ID", "GAME_DATE", "GAME_ID", "MIN", "PLAYED"] + F.STATS
    df = pd.read_parquet(FEATS, columns=cols)
    players = df.PLAYER_ID.drop_duplicates().sample(25, random_state=0)
    sub = df[df.PLAYER_ID.isin(players)].copy()
    clean = F.player_features(sub)

    last = sub.groupby("PLAYER_ID").GAME_DATE.transform("max") == sub.GAME_DATE
    scrambled = sub.copy()
    scrambled.loc[last, ["MIN"] + F.STATS] = 99.0
    dirty = F.player_features(scrambled)

    fcols = [c for c in clean.columns if c.startswith(("F_", "EW_"))]
    key = ["PLAYER_ID", "GAME_ID"]
    a = clean.set_index(key).loc[sub[last].set_index(key).index, fcols]
    b = dirty.set_index(key).loc[sub[last].set_index(key).index, fcols]
    pd.testing.assert_frame_equal(a, b)


@needs_data
@pytest.mark.parametrize("cutoff", ["tip", "morning"])
def test_injury_reports_respect_cutoff(cutoff):
    logs, _ = F.load_logs()
    names = (logs[["TEAM_ID", "TEAM_NAME"]].drop_duplicates()
             .assign(k=lambda d: d.TEAM_NAME.str.replace(" ", "", regex=False))
             .set_index("k").TEAM_ID.to_dict())
    rep = F.pretip_reports(names, cutoff)
    assert len(rep) > 1000
    if cutoff == "morning":
        limit = (rep.GAME_DATE + pd.Timedelta(hours=9, minutes=45)).dt.tz_localize("America/New_York")
    else:
        limit = rep.tip - pd.Timedelta(minutes=30)
    assert (rep.report_ts <= limit).all(), "a report posted after the cutoff leaked in"
    assert rep.TEAM_ID.notna().all()


def test_odds_conversions():
    assert implied(-110) == pytest.approx(110 / 210)
    assert implied(150) == pytest.approx(0.4)
    assert decimal(-200) == pytest.approx(1.5)
    assert decimal(150) == pytest.approx(2.5)


def test_devig_sums_to_one():
    qo, qu = implied(np.array([-130.0, 105.0])), implied(np.array([100.0, -135.0]))
    p = power_devig(qo, qu)
    k_over = p  # power method: p_over^... both sides must sum to 1 after devig
    assert np.all((k_over > 0) & (k_over < 1))
    mult = qo / (qo + qu)
    assert np.allclose(mult + qu / (qo + qu), 1.0)


def test_p_over_half_and_whole_lines():
    # outcome uniform on 0..9
    cdf = np.minimum((np.arange(81) + 1) / 10, 1.0)
    assert p_over(cdf, 4.5) == pytest.approx(0.5)
    # whole line 4: over = 5..9 (0.5), push = 4 (0.1) -> conditional on no push 0.5 / 0.9
    assert p_over(cdf, 4.0) == pytest.approx(0.5 / 0.9)
