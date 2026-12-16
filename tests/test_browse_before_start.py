"""Browse the song before Start (#92): idle with Reference = Melody and a song chosen, a click or a drag on the Timeline
and the arrow keys move the preview (melody line, Lyrics line, playhead) to that time. Start then begins where the
preview stands; a set Section still decides where Start begins. Browsing starts no Take and scores nothing."""
import numpy as np
import pytest
from app_speed import APP_SPEED
from qa_helpers import LEAD_S, NOTES, singing_song

from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA

NOTE_S = NOTES[0][1]
MIDI = [60, 65, 61, 68, 62]            # the oracle song's notes (cents from A4 = -900, -400, ...), twice over


def line(text, start, step=0.3):
    timed = [LyricWord(w, round(start + i * step, 3), round(start + (i + 1) * step, 3))
             for i, w in enumerate(text.split())]
    return LyricLine(text, timed, timed[0].start_s, timed[-1].end_s, False, -1.0, False)


SONG = Lyrics([line("one two", LEAD_S), line("three four five", LEAD_S + 2 * NOTE_S),
               line("six seven", LEAD_S + 4 * NOTE_S)], "file", {"name": "test"}, "test", "2026-12-15T00:00:00", "ok")
SECOND_LINE_S, THIRD_LINE_S = LEAD_S + 2 * NOTE_S, LEAD_S + 4 * NOTE_S


@pytest.fixture
def song(tmp_path):
    song = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0)       # 8.5 s
    store.save(song.dir, SONG)
    return song


def browser(home, song, **kw):
    qa = QA(home, mic="echo", time_scale=kw.pop("time_scale", APP_SPEED), **kw)
    qa.set("reference_box", "Melody")
    qa.set("song_box", song.meta.title)
    qa.set("guide_box", True)                    # the echo singer sings what plays
    qa.set("guide_slider", 100)
    qa.set("backing_slider", 0)
    return qa


def midi_under_the_centre_line(qa):
    plot = qa.plot_data()
    x, y = plot["reference_x"], plot["reference_midi"]
    at = int(np.nanargmin(np.abs(x - plot["now"]) + np.where(np.isfinite(y), 0.0, 1e9)))
    return float(y[at])


def lyrics_line(qa):
    return qa.lyrics_shown()["line"]


def no_take_ran(qa):
    return not qa.running and qa.takes() == [] and qa.window._runner is None and not qa.window._timer.isActive()


# --- the preview moves ----------------------------------------------------------------------------------------------------
def test_a_click_on_the_timeline_before_start_moves_the_preview_start_the_plot_the_lyrics_and_the_playhead(tmp_path, song):
    with browser(tmp_path, song) as qa:
        assert qa.preview_at() == 0.0 and lyrics_line(qa) == "one two"
        qa.seek(LEAD_S + NOTE_S + 0.1)                                      # inside the second note
        assert qa.preview_at() == pytest.approx(LEAD_S + NOTE_S + 0.1)
        assert midi_under_the_centre_line(qa) == pytest.approx(MIDI[1], abs=0.2)
        assert qa.window.timeline.playhead_s == pytest.approx(LEAD_S + NOTE_S + 0.1)
        qa.seek(THIRD_LINE_S + 0.1)
        assert qa.preview_at() == pytest.approx(THIRD_LINE_S + 0.1) and lyrics_line(qa) == "six seven"
        assert midi_under_the_centre_line(qa) == pytest.approx(MIDI[4], abs=0.2)
        qa.seek(SECOND_LINE_S + 0.1)
        assert lyrics_line(qa) == "three four five"                         # backwards too
        assert no_take_ran(qa)


def test_dragging_the_playhead_before_start_moves_the_preview_where_it_is_dropped(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.drag_playhead(THIRD_LINE_S + 0.1)
        assert qa.preview_at() == pytest.approx(THIRD_LINE_S + 0.1)
        assert lyrics_line(qa) == "six seven"
        assert midi_under_the_centre_line(qa) == pytest.approx(MIDI[4], abs=0.2)
        assert no_take_ran(qa)


def test_while_the_playhead_is_dragged_before_start_the_preview_follows_it_live(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.move_playhead(LEAD_S + NOTE_S + 0.1)                             # grabbed, moving, not dropped yet
        assert qa.preview_at() == pytest.approx(LEAD_S + NOTE_S + 0.1)
        assert midi_under_the_centre_line(qa) == pytest.approx(MIDI[1], abs=0.2)
        assert qa.lyrics_shown()["line"] == "one two"
        qa.move_playhead(THIRD_LINE_S + 0.1)
        assert qa.preview_at() == pytest.approx(THIRD_LINE_S + 0.1)
        assert qa.lyrics_shown()["line"] == "six seven"
        assert qa.window.timeline.playhead_s == pytest.approx(THIRD_LINE_S + 0.1)      # the mouse is not fought
        qa.drag_playhead(SECOND_LINE_S + 0.1)                               # ...and dropped
        assert qa.preview_at() == pytest.approx(SECOND_LINE_S + 0.1)
        assert qa.lyrics_shown()["line"] == "three four five"
        assert no_take_ran(qa)


def test_during_a_take_the_song_jumps_only_where_the_playhead_is_dropped(tmp_path, song):
    with browser(tmp_path, song) as qa:
        with qa.hub.held():                                                 # the clock stands: nothing plays meanwhile
            qa.start_take()
            qa.move_playhead(THIRD_LINE_S)
            assert qa.window._backing.pending_seek_s() is None                # no jump while it is held
            qa.drag_playhead(THIRD_LINE_S)
            assert qa.window._backing.pending_seek_s() == pytest.approx(THIRD_LINE_S)    # the drop jumps
        qa.stop_take()


def test_the_arrow_keys_move_the_preview_five_seconds_and_stop_at_the_ends_of_the_song(tmp_path, song):
    with browser(tmp_path, song) as qa:
        duration = qa.window.timeline.duration_s
        qa.press("Right")
        assert qa.preview_at() == pytest.approx(5.0)
        assert lyrics_line(qa) == "six seven"
        qa.press("Right")
        assert qa.preview_at() == pytest.approx(duration)                 # not past the end
        qa.press("Left")
        assert qa.preview_at() == pytest.approx(duration - 5.0)
        qa.press("Left"), qa.press("Left")
        assert qa.preview_at() == 0.0                                      # not before the start
        assert lyrics_line(qa) == "one two"
        assert no_take_ran(qa)


def test_browsing_does_nothing_outside_melody_and_a_new_song_starts_again_at_its_own_start(tmp_path, song):
    other = singing_song(tmp_path, notes=NOTES, title="Another Song")
    with browser(tmp_path, song) as qa:
        qa.set("reference_box", "Nearest note")
        qa.seek(3.0)
        qa.press("Right")
        qa.set("reference_box", "Melody")
        assert qa.preview_at() == 0.0
        qa.seek(3.0)
        assert qa.preview_at() == pytest.approx(3.0)
        qa.set("song_box", other.meta.title)
        assert qa.preview_at() == 0.0
        assert no_take_ran(qa)


def test_a_click_after_a_take_browses_again(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.start_take()
        qa.wait_until(lambda: qa.song_position() >= 0.5, timeout_s=30)
        qa.stop_take()
        taken = len(qa.takes())
        qa.seek(THIRD_LINE_S + 0.1)
        assert qa.preview_at() == pytest.approx(THIRD_LINE_S + 0.1) and lyrics_line(qa) == "six seven"
        assert len(qa.takes()) == taken and not qa.running


# --- Start -----------------------------------------------------------------------------------------------------------------
def test_start_after_browsing_begins_at_the_previewed_time_and_the_take_is_in_tune(tmp_path, song):
    with browser(tmp_path, song) as qa:
        at = LEAD_S + 2 * NOTE_S
        qa.seek(at)
        with qa.hub.held():                                 # the clock stands: the first block is not played yet
            qa.click("button")
            assert qa.running and qa.song_position() == pytest.approx(at, abs=0.01)
        qa.wait_until(lambda: qa.song_position() >= at + 2 * NOTE_S, timeout_s=60)
        qa.stop_take()
        rows = qa.takes()
        assert len(rows) == 1 and float(rows[0]["pct_in_tune"]) >= 90        # the echo singer stays in sync from there


def test_start_without_browsing_begins_at_the_song_start_as_before(tmp_path, song):
    with browser(tmp_path, song) as qa:
        with qa.hub.held():
            qa.click("button")
            assert qa.song_position() == pytest.approx(0.0, abs=0.01)
        qa.stop_take()


def test_with_a_section_set_start_begins_at_the_section_start_after_browsing_elsewhere(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.mark_section(3.0, 5.0)
        assert qa.preview_at() == pytest.approx(3.0)                      # a Section puts the preview at its start
        qa.seek(6.0)
        assert qa.preview_at() == pytest.approx(6.0)                      # browsing may go elsewhere
        with qa.hub.held():
            qa.click("button")
            assert qa.song_position() == pytest.approx(3.0, abs=0.01)        # Start still begins at the Section
        qa.stop_take()


def test_with_a_looping_section_start_is_the_first_pass_from_its_lead_in_after_browsing_elsewhere(tmp_path, song):
    with browser(tmp_path, song, time_scale=1.0) as qa:
        qa.mark_section(3.0, 5.0)
        qa.set("loop_box", True)
        qa.seek(6.0)
        qa.start_take()
        qa.wait_until(lambda: qa.song_position() >= 1.5, timeout_s=30)
        assert qa.pass_index() == 1 and qa.song_position() < 5.2       # not at 6.0
        qa.stop_take()


def test_moving_or_marking_a_section_moves_the_preview_to_it_again(tmp_path, song):
    with browser(tmp_path, song) as qa:
        qa.seek(6.0)
        qa.mark_section(1.0, 2.0)
        assert qa.preview_at() == pytest.approx(1.0)
        qa.seek(6.0)
        qa.window.timeline.set_section(2.0, 4.0)                              # its edges dragged...
        qa.window.timeline.section_changed.emit(2.0, 4.0)                    # ...and dropped
        assert qa.preview_at() == pytest.approx(2.0)
