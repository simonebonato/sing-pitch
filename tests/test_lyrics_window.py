"""The Lyrics row between the plot and the Timeline (ui/lyrics_view.py): the line being sung with its word lit, the next
line under it; shown with the Timeline (Melody), and never a change of the window's size (#52, #66)."""
import pytest
from app_speed import APP_SPEED
from qa_helpers import LEAD_S, NOTES, singing_song

from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA
from sing_pitch.ui.lyrics_view import LEAD_S as SHOW_LEAD_S, UPCOMING_S, moment

NOTE_S = NOTES[0][1]                      # each note of the oracle song lasts this long


def line(text, start, step=0.3, skipped=False, doubtful=False):
    words = text.split()
    if skipped:
        return LyricLine(text, [LyricWord(w, None, None) for w in words], None, None, True, None, False)
    timed = [LyricWord(w, round(start + i * step, 3), round(start + (i + 1) * step, 3)) for i, w in enumerate(words)]
    return LyricLine(text, timed, timed[0].start_s, timed[-1].end_s, False, -1.0, doubtful)


def lyrics(*lines):
    return Lyrics(list(lines), "file", {"name": "test"}, "test", "2026-12-06T00:00:00", "ok")


SONG = lyrics(line("one two", LEAD_S), line("not in this version", 0, skipped=True),
              line("three four five", LEAD_S + 2 * NOTE_S), line("six seven", LEAD_S + 4 * NOTE_S, doubtful=True))


# --- what is shown when ----------------------------------------------------------------------------------------------
def test_the_line_shows_a_little_before_its_first_word_and_lights_each_word_as_it_is_sung():
    first = SONG.lines[0]
    early = moment(SONG, first.start_s - SHOW_LEAD_S - 0.05)
    assert early.line is first and early.upcoming                      # coming up: shown dim, nothing lit
    assert moment(SONG, first.start_s - SHOW_LEAD_S / 2).word == -1    # on screen, the first word not sung yet
    m = moment(SONG, first.words[1].start_s + 0.01)
    assert m.line is first and m.word == 1 and not m.upcoming
    assert m.next is SONG.lines[2]                                      # the next line: the skipped one is never shown


def test_a_line_stays_until_the_next_one_is_due_and_in_a_long_pause_the_next_one_comes_up_dim():
    first, third = SONG.lines[0], SONG.lines[2]
    assert moment(SONG, third.start_s - SHOW_LEAD_S - 0.01).line is first       # held: the next is not due yet
    assert moment(SONG, third.start_s - SHOW_LEAD_S + 0.01).line is third
    gap = lyrics(line("before the solo", 1.0), line("after the solo", 20.0))
    assert moment(gap, 10.0).line is None                                       # mid-solo: nothing
    coming = moment(gap, 20.0 - UPCOMING_S + 0.5)
    assert coming.line is gap.lines[1] and coming.upcoming
    assert moment(SONG, SONG.lines[0].start_s - UPCOMING_S - 1).line is None
    assert moment(SONG, SONG.lines[-1].end_s + 5).line is None
    assert moment(None, 1.0).line is None


def test_a_line_still_being_sung_gives_way_when_the_next_line_starts():
    held = line("hold it", 10.0)                                 # "it" stretched past the next line's start
    held = LyricLine(held.text, [held.words[0], LyricWord("it", 10.3, 14.0)], 10.0, 14.0, False, -1.0, False)
    after = line("next one", 12.0)
    song = lyrics(held, after)
    assert moment(song, 12.0 - SHOW_LEAD_S + 0.05).line is held      # still sung: kept past the next one's lead
    assert moment(song, 12.0 - 0.05).line is held
    shown = moment(song, 12.0 + 0.05)
    assert shown.line is after and not shown.upcoming                # the next line has started: it is shown


def test_a_line_whose_words_are_all_sung_shows_them_all_lit():
    first = SONG.lines[0]
    m = moment(SONG, first.end_s + 0.05)
    assert m.line is first and m.word == len(first.words)


# --- the window ------------------------------------------------------------------------------------------------------
def window_sizes(win):
    return (win.size().width(), win.size().height(), win.minimumSize().width(), win.minimumSize().height(),
            win.minimumSizeHint().width(), win.minimumSizeHint().height())


@pytest.fixture
def song_with_lyrics(tmp_path):
    song = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0)
    store.save(song.dir, SONG)
    return song


def test_the_lyrics_show_over_the_plot_in_melody_and_follow_the_take(tmp_path, song_with_lyrics):
    # real time: the song is 7 s long, and a machine that cannot keep up at APP_SPEED would let it end between checks
    with QA(tmp_path, mic="echo", time_scale=1.0) as qa:
        view = qa.window._lyrics_view
        assert not view.isVisible()                                     # Nearest note: no song, no Lyrics
        before = window_sizes(qa.window)
        qa.set("reference_box", "Melody")
        qa.set("song_box", song_with_lyrics.meta.title)
        qa.set("guide_box", True)                                       # the echo singer sings what plays
        assert view.isVisible() and view.current.line.text == "one two"  # the preview: where Start begins
        assert view.isVisible() == qa.window.timeline.isVisible()        # a row of its own, with the Timeline
        assert view.geometry().bottom() < qa.window.timeline.geometry().top()
        qa.start_take()
        third = SONG.lines[2]
        qa.wait_until(lambda: view.current.line == third and view.current.word >= 1, timeout_s=10)
        assert view.isVisible()
        assert window_sizes(qa.window) == before                        # the Timeline's room includes it: no change
        qa.stop_take()
        qa.set("reference_box", "Nearest note")
        assert not view.isVisible()


def test_a_song_without_lyrics_shows_none_and_new_lyrics_show_when_the_song_is_chosen_again(tmp_path):
    song = singing_song(tmp_path, notes=NOTES * 2, tail_s=1.0)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        view = qa.window._lyrics_view
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        assert view.lyrics is None and view.current.line is None and view.isVisible()   # the row, with a hint
        store.save(song.dir, SONG)                                     # `sing-pitch lyrics` while the window is open
        qa.set("reference_box", "Nearest note")
        qa.set("reference_box", "Melody")
        assert view.lyrics == SONG and view.isVisible()


# --- review of PR #86 -------------------------------------------------------------------------------------------------
def test_a_line_moved_past_the_next_one_in_the_editor_does_not_hide_it():
    from sing_pitch.lyrics import edit

    a, b = line("first words", 10.0, step=1.0), line("second words", 13.0, step=1.0)      # 10-12 s and 13-15 s
    moved = edit.shift(lyrics(a, b), [0], 4.0)                                             # a now 14-16 s
    assert moment(moved, 13.0).line == b
    assert moment(moved, 15.5).line == moved.lines[0]                                      # after b ends


def test_lyrics_with_every_line_marked_not_sung_do_not_say_the_song_has_none(qtbot):
    from sing_pitch.ui.lyrics_view import NO_LYRICS, LyricsStrip

    view = LyricsStrip()
    qtbot.addWidget(view)
    view.set_lyrics(None)
    assert view.hint == NO_LYRICS
    none_sung = lyrics(line("gone", 0, skipped=True))
    view.set_lyrics(none_sung)
    assert view.lyrics == none_sung and view.hint != NO_LYRICS and view.current.line is None
    view.set_lyrics(SONG)
    assert view.hint is None
