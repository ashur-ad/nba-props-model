"""Alerts: only rule-passing picks over 55%, each sent once, with a readable message."""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import alerts as A  # noqa: E402


def _board():
    base = dict(event_id="e1", app="prizepicks", stat="PTS", game="GSW @ NOP", tip=pd.Timestamp("2026-12-08T01:10Z"),
                sharp_lines="pinnacle: 11.5", why="")
    return pd.DataFrame([
        {**base, "player": "A One", "line": 10.5, "side": "over", "sharp_p": 0.58},
        {**base, "player": "B Two", "line": 4.5, "side": "under", "sharp_p": 0.56, "stat": "REB"},
        {**base, "player": "C Three", "line": 7.5, "side": "over", "sharp_p": 0.53},       # under 55%
        {**base, "player": "D Four", "line": 7.5, "side": "over", "sharp_p": 0.60, "why": "he's questionable"},
    ]).sort_values("sharp_p", ascending=False)


def test_only_new_rule_passing_picks_over_threshold():
    b = _board()
    first = A.new_picks(b, pd.DataFrame(columns=A.KEY))
    assert list(first.player) == ["A One", "B Two"]
    again = A.new_picks(b, first[A.KEY])
    assert again.empty


def test_message_reads_like_a_pick():
    r = next(_board().query("player == 'A One'").itertuples(index=False))
    title, body = A.message(r)
    assert title == "MORE 10.5 points - A One"
    assert "PrizePicks" in body and "58% to hit" in body and "5:10 PM PT" in body


def test_no_topic_means_no_alerts(monkeypatch, tmp_path):
    monkeypatch.delenv("NTFY_TOPIC", raising=False)
    monkeypatch.setattr(A, "ROOT", tmp_path)
    assert A.check("2026-12-07") == 0


def test_same_pick_on_two_apps_is_one_alert():
    b = _board()
    two = pd.concat([b, b[b.player == "A One"].assign(app="underdog")])
    out = A.new_picks(two, pd.DataFrame(columns=A.KEY))
    a = out[out.player == "A One"]
    assert len(a) == 1 and a.app_list.iloc[0] == "PrizePicks, Underdog"
    # priced apps (Dabble) never alert
    assert A.new_picks(b.assign(app="dabble_us_dfs"), pd.DataFrame(columns=A.KEY)).empty
    # and once sent from one app, it isn't sent again from the other
    assert A.new_picks(two, out[A.KEY]).empty
