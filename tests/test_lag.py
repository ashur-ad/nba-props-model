"""Checks for the lag study's bookkeeping on a tiny made-up game."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import lag_study as LS  # noqa: E402

TIP = pd.Timestamp("2026-12-03T00:00:00Z")


def _row(mins_before, book, line, over=-110, under=-110, player="joe smith"):
    return dict(polled_at=TIP - pd.Timedelta(minutes=mins_before), event_id="e1", commence=TIP, day="2026-12-02",
                home="H", away="A", book=book, stat="PTS", player=player, line=line, over=over, under=under,
                book_update=None)


def _game():
    # sharp books move 20.5 -> 18.5 at 60 min before tip (a teammate's news); PrizePicks follows 6 min later,
    # Underdog never moves
    ch = [_row(90, b, 20.5) for b in ("pinnacle", "fanduel", "prizepicks", "underdog")]
    ch += [_row(60, "pinnacle", 18.5), _row(60, "fanduel", 18.5), _row(54, "prizepicks", 18.5)]
    ch = pd.DataFrame(ch)
    ch["commence"] = pd.to_datetime(ch.commence, utc=True)
    polls = pd.DataFrame(dict(polled_at=[TIP - pd.Timedelta(minutes=m) for m in (90, 60, 59, 57, 54, 50, 40)],
                              event_id="e1", reason="base", credits=4, ok=True, books=""))
    return ch, polls


def test_lag_measured_and_censored():
    ch, po = _game()
    s = LS.states_at_polls(ch, po)
    sh, cons = LS.sharp_table(s)
    lags = LS.lag_events(s, cons).set_index("app")
    assert lags.loc["prizepicks", "followed"] and abs(lags.loc["prizepicks", "lag_min"] - 6) < 1e-6
    # Underdog never followed: censored at the last poll (40 min before tip), so 20 minutes stale
    assert not lags.loc["underdog", "followed"] and abs(lags.loc["underdog", "lag_min"] - 20) < 1e-6
    share, n = LS.stale_share(lags.reset_index(), 5)
    assert n == 2 and share == 1.0


def test_stale_app_line_is_flagged_under():
    ch, po = _game()
    s = LS.states_at_polls(ch, po)
    sh, _ = LS.sharp_table(s)
    # at 57 min before tip Underdog still says 20.5; the sharp books are at 18.5 (even money) -> under 20.5 is good
    pmf = np.diff(np.r_[0, [min(1, max(0, (x - 8) / 22)) for x in range(41)]])  # flat-ish pmf on 8..30
    pmf = pmf / pmf.sum()
    pmfs = {("2026-12-02", "joe smith", "PTS"): pmf}
    pk = LS.picks(s, sh, pmfs)
    # both apps sat at a stale 20.5, but it's one prop: one pick, the first app seen
    assert len(pk) == 1 and pk.side.iloc[0] == "under" and pk.how.iloc[0] == "shifted"
    assert pk.p_side.iloc[0] > 0.55
    # the overs-only arm (v3) takes nothing here
    assert LS.picks(s, sh, pmfs, sides=("over",)).empty


def test_never_both_sides_of_one_prop():
    # app shows 22.5 then 16.5 while the sharp books sit at 19.5: under 22.5 qualifies first, so over 16.5 later
    # (the other side of the same prop) must not become a second pick
    ch = [_row(90, b, 19.5) for b in ("pinnacle", "fanduel")] + [_row(90, "prizepicks", 22.5),
                                                                 _row(60, "prizepicks", 16.5)]
    ch = pd.DataFrame(ch)
    ch["commence"] = pd.to_datetime(ch.commence, utc=True)
    po = pd.DataFrame(dict(polled_at=[TIP - pd.Timedelta(minutes=m) for m in (90, 60)], event_id="e1",
                           reason="base", credits=4, ok=True, books=""))
    s = LS.states_at_polls(ch, po)
    sh, _ = LS.sharp_table(s)
    pmf = np.full(41, 1 / 41)
    pk = LS.picks(s, sh, {("2026-12-02", "joe smith", "PTS"): pmf})
    assert len(pk) == 1 and pk.side.iloc[0] == "under"


def test_burst_poll_without_combos_does_not_pull_them():
    import line_logger as LL
    store = LL.Store.__new__(LL.Store)
    store.state, store.new_changes = {}, []
    ev = dict(id="e1", commence_time="2026-12-05T00:00:00Z", home_team="A", away_team="B")
    row = lambda stat, line: dict(book="pinnacle", stat=stat, player="x", line=line, over=-110, under=-110,
                                  book_update=None)
    LL.record(store, ev, pd.DataFrame([row("PTS", 20.5), row("PRA", 35.5)]), "t0")
    # burst: singles only, PTS moved 1 -> trigger, PRA untouched
    assert LL.record(store, ev, pd.DataFrame([row("PTS", 21.5)]), "t1", LL.SINGLE_MARKETS.values())
    assert store.state[("e1", "pinnacle", "PRA", "x")][0] == 35.5
    # a combo-only move never triggers a burst
    assert not LL.record(store, ev, pd.DataFrame([row("PTS", 21.5), row("PRA", 38.5)]), "t2")
