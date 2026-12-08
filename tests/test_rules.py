"""Checks for the v2 pick rules on a hand-built context (no data files needed)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import pick_rules as R  # noqa: E402

T = pd.Timestamp("2026-12-04T23:00:00Z")
DAY = "2026-12-04"


def _ctx(spread=np.nan, statuses=()):
    c = R.Context.__new__(R.Context)
    c.logs = pd.DataFrame(dict(key=["benchguy", "starguy", "teammate"], d=pd.Timestamp("2026-12-02"),
                               min_avg=[18.0, 35.0, 28.0], team="lakers"))
    inj = pd.DataFrame([dict(report_ts=T - pd.Timedelta(hours=1), team="lakers", key=k, CurrentStatus=s)
                        for k, s in statuses], columns=["report_ts", "team", "key", "CurrentStatus"])
    inj["report_ts"] = pd.to_datetime(inj.report_ts, utc=True)
    c.inj = inj
    c.report_times = pd.DatetimeIndex(inj.report_ts.unique()).sort_values()
    c.games = pd.DataFrame(dict(polled_at=[T - pd.Timedelta(minutes=5)], event_id="e1", spread_home=spread))
    c._players, c._reports = {}, {}
    return c


def _check(ctx, player, side, books=("pinnacle", "fanduel"), how="exact", shift=0.0):
    return R.check(ctx, player, DAY, T, "e1", side, how, shift, books)


def test_clean_pick_passes():
    assert _check(_ctx(), "bench guy", "under") == []


def test_needs_pinnacle_and_a_second_book():
    assert _check(_ctx(), "bench guy", "under", books=("fanduel", "draftkings"))
    assert _check(_ctx(), "bench guy", "under", books=("pinnacle",))


def test_big_line_gap_fails():
    assert _check(_ctx(), "bench guy", "under", how="shifted", shift=1.5)
    assert _check(_ctx(), "bench guy", "under", how="shifted", shift=1.0) == []


def test_teammate_out_blocks_unders_except_stars():
    ctx = _ctx(statuses=[("teammate", "Out")])
    assert _check(ctx, "bench guy", "under")
    assert _check(ctx, "bench guy", "over") == []
    assert _check(ctx, "star guy", "under") == []


def test_questionable_player_gets_no_pick():
    assert _check(_ctx(statuses=[("benchguy", "Questionable")]), "bench guy", "over")


def test_injury_report_after_pick_time_is_ignored():
    ctx = _ctx(statuses=[("teammate", "Out")])
    ctx.inj["report_ts"] = ctx.inj.report_ts + pd.Timedelta(hours=2)
    ctx.report_times = pd.DatetimeIndex(ctx.inj.report_ts.unique()).sort_values()
    assert _check(ctx, "bench guy", "under") == []


def test_blowout_rules():
    ctx = _ctx(spread=-12.5)
    assert _check(ctx, "bench guy", "under")
    assert _check(ctx, "star guy", "over")
    assert _check(ctx, "star guy", "under") == []


def test_combo_arm_needs_fanduel_and_draftkings_not_pinnacle():
    ctx = _ctx()
    ok = R.check(ctx, "bench guy", DAY, T, "e1", "under", "exact", 0.0, ("fanduel", "draftkings"), combo=True)
    assert ok == []
    assert R.check(ctx, "bench guy", DAY, T, "e1", "under", "exact", 0.0, ("pinnacle", "fanduel"), combo=True)
    # the other rules still apply to combos
    ctx = _ctx(statuses=[("teammate", "Out")])
    assert R.check(ctx, "bench guy", DAY, T, "e1", "under", "exact", 0.0, ("fanduel", "draftkings"), combo=True)


def test_priced_apps_must_beat_their_own_price():
    import pickem_board as PB
    assert {"prizepicks", "underdog", "pick6"} == PB.FLAT_APPS
    assert "parlayplay" not in PB.FLAT_APPS and "dabble_us_dfs" not in PB.FLAT_APPS
