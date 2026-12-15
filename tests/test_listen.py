"""Listen before Start (#94): idle with Reference = Melody and a song chosen, Listen plays the song from the previewed spot
(Backing and Guide vocal at the set volumes and Speed) with the plot, the Lyrics and the playhead following. It runs no
Take, scores nothing and saves nothing. Space and Stop end it and the preview stays where the song stopped; Start while
listening ends it first, then starts the Take there."""
import pytest
from app_speed import APP_SPEED
from qa_helpers import LEAD_S, NOTES, singing_song
from test_browse_before_start import MIDI, SONG, THIRD_LINE_S, browser, lyrics_line, midi_under_the_centre_line

from sing_pitch.lyrics import store
from sing_pitch.qa import QA


@pytest.fixture
def song(tmp_path):
    song = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0)       # 8.5 s
    store.save(song.dir, SONG)
    return song


def heard(qa):
    """The song time the playhead (and so the Lyrics row) stands at."""
    return qa.window.timeline.playhead_s


def streams_open(qa):
    return len(qa.hub._outputs)


def nothing_was_taken(qa):
    return qa.takes() == [] and not qa.running and qa.window._runner is None


# --- the control ----------------------------------------------------------------------------------------------------------
def test_listen_is_enabled_only_with_melody_and_a_song_chosen(tmp_path, song):
    with browser(tmp_path, song) as qa:
        assert qa.widget("listen_button").isEnabled()
        qa.set("reference_box", "Nearest note")
        assert not qa.widget("listen_button").isEnabled()
        qa.set("reference_box", "Key")
        assert not qa.widget("listen_button").isEnabled()
        qa.set("reference_box", "Melody")
        assert qa.widget("listen_button").isEnabled()


def test_listen_is_disabled_with_no_song_in_the_library(tmp_path):
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        assert not qa.widget("listen_button").isEnabled()


# --- listening ------------------------------------------------------------------------------------------------------------
def test_listening_plays_from_the_preview_follows_with_plot_lyrics_and_playhead_and_runs_no_take(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(LEAD_S + 0.1)                                   # the preview stands inside the first note
        with qa.hub.held():
            qa.click("listen_button")
            assert qa.listening and streams_open(qa) == 1
            assert qa.song_position() == pytest.approx(LEAD_S + 0.1, abs=0.01)      # from the previewed spot
        assert lyrics_line(qa) == "one two"
        qa.wait_until(lambda: heard(qa) >= THIRD_LINE_S + 0.1, timeout_s=60)
        assert lyrics_line(qa) == "six seven"                   # the Lyrics followed
        assert qa.preview_at() == pytest.approx(heard(qa), abs=0.2)
        assert qa.window.timeline.playhead_s == pytest.approx(qa.window.preview_at_s, abs=0.2)
        qa.press("Space")                                       # the plot stood at the spot the preview now names
        at = (qa.preview_at() - LEAD_S) / NOTES[0][1]
        assert midi_under_the_centre_line(qa) == pytest.approx((MIDI * 2)[int(at)], abs=0.2)
        assert nothing_was_taken(qa) and "in tune" not in qa.summary()     # no score shown


def test_listening_scores_nothing_and_saves_no_take_through_a_whole_listen(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: not qa.listening, timeout_s=90)   # the song ends and Listen with it
        assert nothing_was_taken(qa) and not (tmp_path / "takes.csv").exists()
        assert streams_open(qa) == 0
        assert qa.widget("listen_button").text() == "Listen"
        assert qa.preview_at() == 0.0                           # back where that Listen began (#108)


# --- Listen to the song's end (#108) ---------------------------------------------------------------------------------------
def test_a_listen_that_reaches_the_end_puts_the_preview_back_where_it_began_so_start_gives_a_take(tmp_path, song):
    with browser(tmp_path, song) as qa:
        began = THIRD_LINE_S + 0.1
        qa.seek(began)
        qa.click("listen_button")
        qa.wait_until(lambda: not qa.listening, timeout_s=90)   # the song ends and Listen with it
        assert qa.preview_at() == pytest.approx(began)
        assert qa.window.timeline.playhead_s == pytest.approx(began)
        assert lyrics_line(qa) == "six seven"                   # the row is at the preview again
        assert qa.summary() == ""                               # no stale "Stopped listening at <the end>"
        with qa.hub.held():
            qa.click("button")
            assert qa.running and qa.song_position() == pytest.approx(began, abs=0.01)
        qa.stop_take()


def test_listen_again_after_it_reached_the_end_plays_from_where_the_first_began(tmp_path, song):
    with browser(tmp_path, song) as qa:
        began = THIRD_LINE_S + 0.1
        qa.seek(began)
        qa.click("listen_button")
        qa.wait_until(lambda: not qa.listening, timeout_s=90)
        with qa.hub.held():
            qa.click("listen_button")
            assert qa.listening and qa.song_position() == pytest.approx(began, abs=0.01)
            assert qa.summary() == "Listening... Space or Stop to stop."
        qa.press("Space")


def test_a_listen_begun_at_the_very_end_puts_the_preview_back_at_the_songs_opening(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(qa.window.timeline.duration_s)                  # a click at the Timeline's far right
        qa.click("listen_button")
        qa.wait_until(lambda: not qa.listening, timeout_s=90)
        assert qa.preview_at() == 0.0 and lyrics_line(qa) == "one two"
        assert qa.summary() == ""


def test_space_stops_listening_and_the_preview_stays_where_the_song_stopped(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 2.0, timeout_s=60)
        qa.press("Space")
        assert not qa.listening and streams_open(qa) == 0
        stopped = qa.preview_at()
        assert 2.0 <= stopped <= 4.0
        qa.wait(1.0)
        assert qa.preview_at() == stopped                    # it stands there
        assert qa.window.timeline.playhead_s == pytest.approx(stopped)
        assert lyrics_line(qa) == ("three four five" if stopped < THIRD_LINE_S else "six seven")
        assert nothing_was_taken(qa)


def test_the_listen_button_stops_it_too_and_start_then_begins_where_it_stopped(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 2.0, timeout_s=60)
        assert qa.widget("listen_button").text() == "Stop listening"
        qa.click("listen_button")
        assert not qa.listening
        stopped = qa.preview_at()
        with qa.hub.held():
            qa.click("button")
            assert qa.running and qa.song_position() == pytest.approx(stopped, abs=0.01)
        qa.stop_take()


def test_start_while_listening_ends_listening_and_leaves_exactly_one_backing_playing(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 1.5, timeout_s=60)
        assert streams_open(qa) == 1
        with qa.hub.held():
            qa.click("button")
            assert qa.running and not qa.listening
            assert streams_open(qa) == 1                        # the Take's Backing alone
            assert qa.song_position() >= 1.0                    # from where Listen was, not from the start
        qa.wait(1.0)
        assert streams_open(qa) == 1
        qa.stop_take()
        assert streams_open(qa) == 0 and len(qa.takes()) == 1   # the Take, not the Listen


def test_a_new_listen_after_a_stop_starts_from_the_new_preview(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 1.0, timeout_s=60)
        qa.press("Space")
        qa.seek(THIRD_LINE_S + 0.1)
        with qa.hub.held():
            qa.click("listen_button")
            assert qa.song_position() == pytest.approx(THIRD_LINE_S + 0.1, abs=0.01)
        qa.press("Space")
        assert streams_open(qa) == 0 and nothing_was_taken(qa)


# --- as during a Take -----------------------------------------------------------------------------------------------------
def test_pause_holds_the_song_and_the_playhead_and_resumes_from_there(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 1.0, timeout_s=60)
        qa.click("pause_button")
        qa.wait_until(lambda: qa.paused, timeout_s=10)
        qa.wait_until(lambda: heard(qa) == pytest.approx(qa.song_position(), abs=1e-6), timeout_s=10)    # on the pause
        at = heard(qa)
        qa.wait(1.0)
        assert heard(qa) == pytest.approx(at, abs=0.01) and qa.listening
        qa.click("pause_button")
        qa.wait_until(lambda: heard(qa) > at + 0.5, timeout_s=60)
        assert qa.listening


def test_a_click_on_the_timeline_jumps_the_song_and_the_lyrics_while_listening(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 0.5, timeout_s=60)
        qa.seek(THIRD_LINE_S + 0.1)
        qa.wait_until(lambda: lyrics_line(qa) == "six seven", timeout_s=60)       # the Lyrics jump with the song
        assert heard(qa) >= THIRD_LINE_S and qa.listening
        assert nothing_was_taken(qa)


def test_the_arrow_keys_jump_five_seconds_while_listening(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.click("listen_button")
        qa.wait_until(lambda: heard(qa) >= 0.5, timeout_s=60)
        qa.press("Right")
        qa.wait_until(lambda: lyrics_line(qa) in (None, "six seven"), timeout_s=60)      # past the first lines
        assert heard(qa) >= 5.0 and qa.listening
        qa.press("Left")
        qa.wait_until(lambda: lyrics_line(qa) in ("one two", "three four five"), timeout_s=60)
        assert heard(qa) < 4.0 and qa.listening and nothing_was_taken(qa)


# --- the mix and Speed ----------------------------------------------------------------------------------------------------
def test_listen_plays_the_backing_and_the_guide_vocal_at_the_set_volumes_and_follows_a_change(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.set("guide_slider", 40)
        qa.set("backing_slider", 70)
        qa.click("listen_button")
        assert qa.window._backing.current_gains == pytest.approx((0.7, 0.4))
        qa.set("guide_slider", 90)
        assert qa.window._backing.current_gains == pytest.approx((0.7, 0.9))
        qa.press("Space")


def test_listen_plays_at_the_set_speed(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.set("speed_box", 70)
        qa.wait_until(lambda: qa.speed_ready(70), timeout_s=120)
        with qa.hub.held():                                     # both clocks read at one moment, the clock stopped
            qa.click("listen_button")
            assert qa.window._backing.speed == pytest.approx(0.7)
            start_app, start_song = qa.app_time(), qa.song_position()
        qa.wait_until(lambda: qa.app_time() >= start_app + 3.0, timeout_s=60)
        with qa.hub.held():
            gained, spent = qa.song_position() - start_song, qa.app_time() - start_app
        assert gained / spent == pytest.approx(0.7, abs=0.03)
        qa.press("Space")


def test_listen_at_a_speed_not_yet_prepared_starts_by_itself_when_it_is_ready(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(LEAD_S + 0.1)
        qa.set("speed_box", 70)
        qa.click("listen_button")                               # pressed at once: 70 % is still being prepared
        assert not qa.listening and streams_open(qa) == 0
        assert "70 %" in qa.summary() and "Press Listen again" not in qa.summary()
        assert qa.widget("listen_button").text() == "Cancel listen"
        with qa.hub.held():
            qa.wait_until(lambda: qa.listening, timeout_s=120)
            assert qa.window._backing.speed == pytest.approx(0.7)
            assert qa.song_position() == pytest.approx(LEAD_S + 0.1, abs=0.01)    # from the previewed spot
        assert qa.widget("listen_button").text() == "Stop listening" and nothing_was_taken(qa)
        qa.press("Space")


def test_pressing_listen_again_while_its_speed_is_prepared_cancels_it(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.set("speed_box", 70)
        qa.click("listen_button")
        qa.click("listen_button")                               # changed his mind
        assert qa.widget("listen_button").text() == "Listen"
        qa.wait_until(lambda: qa.speed_ready(70), timeout_s=120)
        assert not qa.listening and streams_open(qa) == 0      # a ready Speed starts a waiting Listen in that same step
