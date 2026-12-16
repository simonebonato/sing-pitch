"""After Stop the plot stays as the Take left it (#109): its x axis keeps the song time the Take showed, for a Take
that began anywhere in the song (browse, Listen, a Section), not the time since the Take began."""
import pytest
from test_browse_before_start import THIRD_LINE_S, browser, song  # noqa: F401  (the song fixture)


def seconds(label: str) -> float:
    m, s = label.split(":")
    return 60 * int(m) + float(s)


def test_after_stop_the_axis_keeps_the_song_time_of_a_take_begun_after_the_opening(tmp_path, song):
    with browser(tmp_path, song) as qa:
        began = THIRD_LINE_S - 1.0
        qa.seek(began)
        qa.start_take()
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= began + 1.5, timeout_s=60)
        qa.stop_take()
        labels = [(x, label) for x, label in qa.axis_labels() if label]
        playhead = qa.window.timeline.playhead_s
        now = qa.plot_data()["now"]
        assert labels, "the axis has song-time labels"
        # the tick nearest the now-line names (about) the song time the Timeline's playhead stands at
        x, label = min(labels, key=lambda xl: abs(xl[0] - now))
        assert seconds(label) == pytest.approx(playhead + (x - now), abs=1.0)
        assert all(seconds(label) >= began - 4.5 for _, label in labels)    # never "time since the Take began"


def test_after_stop_the_axis_is_the_one_shown_during_the_take(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(THIRD_LINE_S - 1.0)
        qa.start_take()
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= THIRD_LINE_S + 0.5, timeout_s=60)
        with qa.hub.held():
            qa.window.tick()
            during = qa.axis_labels()
            qa.stop_take()
            after = qa.axis_labels()
        assert [label for _, label in after] == [label for _, label in during]


def test_after_a_replay_ends_the_axis_keeps_the_song_time_the_replay_showed(tmp_path, song):
    with browser(tmp_path, song) as qa:
        began = THIRD_LINE_S - 1.0
        qa.seek(began)
        qa.start_take()
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= began + 1.5, timeout_s=60)
        qa.stop_take()
        qa.click("replay_button")
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= began + 1.0, timeout_s=60)
        with qa.hub.held():
            qa.window.tick()
            during = qa.axis_labels()
            qa.click("replay_button")                           # Stop replay
            assert not qa.replaying
            after = qa.axis_labels()
        assert [label for _, label in after] == [label for _, label in during]


def test_a_click_on_the_timeline_after_stop_gives_the_axis_of_the_new_preview(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(THIRD_LINE_S - 1.0)
        qa.start_take()
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= THIRD_LINE_S + 0.5, timeout_s=60)
        qa.stop_take()
        qa.seek(1.0)
        now = qa.plot_data()["now"]
        x, label = min(((x, label) for x, label in qa.axis_labels() if label), key=lambda xl: abs(xl[0] - now))
        assert seconds(label) == pytest.approx(1.0 + (x - now), abs=0.01)
