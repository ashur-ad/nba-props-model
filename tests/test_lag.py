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
    pk = LS.picks(s, sh, {("2026-12-02", "joe smith", "PTS"): pmf})
    ud = pk[pk.app == "underdog"]
    assert len(ud) == 1 and ud.side.iloc[0] == "under" and ud.how.iloc[0] == "shifted"
    assert ud.p_side.iloc[0] > 0.55
