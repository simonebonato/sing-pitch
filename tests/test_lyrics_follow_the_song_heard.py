"""#91: the Lyrics row follows the song heard for the whole song: every line is on screen within LYRICS_BOUND_S of
when it is due on the song-heard clock, over a full play, at Speed 70 %, after a pause, after a Timeline jump,
across loop Passes and in a replay.

The real window on the fake mic and output (QA driver). The song is synthetic: one short line of Lyrics per note, so
the line changes every 0.7 s and a row that drifts by a few hundred ms over the song shows the wrong line. The truth
is the fake output's own record of which song frame it played when (QA.song_heard), not the window's clock; the line
due at a song time comes from the Lyrics themselves (due). The checks are at a fixed list of app times (the fake audio
clock, CHECK_EVERY_S apart): at each, the clock is stopped, the window redraws and the row is read against the song
heard at that same moment. A slow machine reaches a check later, never skips it, so the number of checks and what each
one compares do not depend on the machine's speed.

A row fed a clock that runs 1 % fast (the size of drift a wrong sample rate or a counted clock gives) is caught: see
test_a_row_that_drifts_is_caught."""
import numpy as np
import pytest
from app_speed import APP_SPEED
from qa_helpers import LEAD_S, NOTES, configure_latency, singing_song

from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA
from sing_pitch.take_store import saved_clock_times
from sing_pitch.ui import lyrics_view
from sing_pitch.ui.lyrics_view import LEAD_S as SHOW_LEAD_S

LYRICS_BOUND_S = 0.3      # the ticket's bound: a line on screen this early or late is still in sync
CHECK_EVERY_S = 0.05      # app time between two checks (dense: the first 0.1-0.3 s after a Start is where a fault hid)
NOTE_S = NOTES[0][1]
REPEATS = 12              # the oracle notes 12 times over: a 42 s song with 60 lines


def lyrics_for(n_lines: int) -> Lyrics:
    """One line per note, two short words each, starting where the note does and sung by the time the next line is
    due (its start - SHOW_LEAD_S): a line still being sung is kept on screen until its last word ends, which would
    hold it past that."""
    lines = []
    for i in range(n_lines):
        start = round(LEAD_S + i * NOTE_S, 3)
        words = [LyricWord(f"l{i}a", start, round(start + 0.15, 3)),
                 LyricWord(f"l{i}b", round(start + 0.15, 3), round(start + 0.28, 3))]
        lines.append(LyricLine(f"l{i}a l{i}b", words, start, words[-1].end_s, False, -1.0, False))
    return Lyrics(lines, "file", {"name": "test"}, "test", "2026-12-15T00:00:00", "ok")


def due(lyrics: Lyrics, song_s: float) -> str | None:
    """The line that should be on screen (sung, not just coming up) at this song time: from a line's first word
    SHOW_LEAD_S early up to the next line's. Lines here are closer than the hold after a line's last word and sung
    before the next is due, so that is the whole rule (docs/lyrics.md, "In the window")."""
    starts = [ln.start_s - SHOW_LEAD_S for ln in lyrics.lines]
    i = int(np.searchsorted(starts, song_s, side="right")) - 1
    if i < 0 or song_s >= lyrics.lines[-1].end_s + lyrics_view.HOLD_S:
        return None
    return lyrics.lines[i].text


def in_sync(lyrics: Lyrics, shown: dict, first_s: float, last_s: float | None = None, also: float | None = None) -> bool:
    """The line shown is the one due at some song time within LYRICS_BOUND_S of [first_s, last_s], the song heard
    from just before the window's redraw to just after it (or of `also`: right after a jump the row shows where the
    song is going, as the Timeline playhead does, before it is heard)."""
    line = None if shown["upcoming"] else shown["line"]
    last_s = first_s if last_s is None else last_s
    spans = [(min(first_s, last_s), max(first_s, last_s))] + ([(also, also)] if also is not None else [])
    for lo, hi in spans:
        steps = max(2, int((hi - lo + 2 * LYRICS_BOUND_S) / 0.02) + 1)
        if any(due(lyrics, at) == line for at in np.linspace(lo - LYRICS_BOUND_S, hi + LYRICS_BOUND_S, steps)):
            return True
    return False


class Watch:
    """Checks the Lyrics row against the song heard at fixed app times, CHECK_EVERY_S apart, with the clock stopped."""

    def __init__(self, qa: QA, lyrics: Lyrics):
        self.qa, self.lyrics = qa, lyrics
        self.due_checks, self.checked, self.bad = 0, 0, []
        self.next_at = qa.app_time() + CHECK_EVERY_S
        self.jumped_to: tuple[float, float] | None = None   # (song time, app time until which the row may show it)

    def seek(self, song_s: float) -> None:
        self.qa.seek(song_s)
        self.jumped_to = (song_s, self.qa.app_time() + 1.0)

    def check(self) -> None:
        """The row now, against the song heard now: the clock stands while the window redraws and both are read."""
        qa = self.qa
        self.due_checks += 1
        with qa.hub.held():
            qa.window.tick()
            heard = qa.song_heard()
            if heard is None:                         # paused: no song is heard
                return
            shown = qa.lyrics_shown()
            also = self.jumped_to[0] if self.jumped_to is not None and qa.app_time() < self.jumped_to[1] else None
            self.checked += 1
            if not in_sync(self.lyrics, shown, heard, also=also):
                self.bad.append((round(qa.app_time(), 2), round(heard, 2), shown["line"], due(self.lyrics, heard)))

    def run(self, seconds: float) -> None:
        """Check at every scheduled app time for the next `seconds` of app time (while the Take runs)."""
        self.next_at = max(self.next_at, self.qa.app_time() + CHECK_EVERY_S)     # not the checks a pause skipped
        end = self.qa.app_time() + seconds
        while self.qa.running and self.next_at <= end:
            self._next()

    def to_the_end(self, timeout_s: float = 120.0) -> None:
        end = self.qa.app_time() + timeout_s
        while self.qa.running and self.next_at <= end:
            self._next()
        assert not self.qa.running, "the song did not end"

    def _next(self) -> None:
        at, self.next_at = self.next_at, self.next_at + CHECK_EVERY_S
        self.qa.wait_until(lambda: self.qa.app_time() >= at or not self.qa.running, timeout_s=CHECK_EVERY_S + 30)
        if self.qa.running:
            self.check()

    def assert_in_sync(self) -> None:
        """No check was off, and checks ran (every scheduled one while the song was heard: a fixed number)."""
        assert self.checked > 0, (self.due_checks, self.checked)
        assert not self.bad, (f"{len(self.bad)} of {self.checked} checks off (app s, heard s, shown, due): "
                              f"{self.bad[:8]}")


@pytest.fixture
def song(tmp_path):
    song = singing_song(tmp_path, notes=NOTES * REPEATS, tail_s=1.0)
    lyrics = lyrics_for(len(NOTES) * REPEATS)
    store.save(song.dir, lyrics)
    configure_latency(tmp_path, 0.12)
    return song, lyrics


def open_song(qa: QA, song) -> None:
    qa.set("reference_box", "Melody")
    qa.set("song_box", song.meta.title)
    qa.set("guide_box", True)                         # the echo singer sings what plays: the tracker has frames
    qa.set("guide_slider", 100)
    qa.set("backing_slider", 0)


def test_over_a_full_play_every_line_is_on_screen_when_it_is_due(tmp_path, song):
    song, lyrics = song
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.start_take()
        watch = Watch(qa, lyrics)
        watch.to_the_end()
    watch.assert_in_sync()


def test_at_speed_70_the_lines_follow_the_slower_song(tmp_path, song):
    song, lyrics = song
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.set("speed_box", 70)
        qa.wait_until(lambda: qa.speed_ready(70), timeout_s=120)
        qa.start_take()
        watch = Watch(qa, lyrics)
        watch.to_the_end(timeout_s=200)
    watch.assert_in_sync()


def test_after_a_pause_and_a_timeline_jump_the_lines_follow_the_song(tmp_path, song):
    song, lyrics = song
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.start_take()
        watch = Watch(qa, lyrics)
        watch.run(6)
        qa.pause()
        qa.wait(2)                                     # paused: nothing is heard, nothing to check
        qa.pause()
        watch.run(6)
        watch.seek(30.0)                               # forward...
        watch.run(5)
        watch.seek(8.0)                                # ...and back
        watch.run(5)
        qa.pause()
        qa.wait(1)
        watch.seek(20.0)                               # a jump while paused, then go on
        qa.pause()
        watch.run(5)
        qa.stop_take()
    watch.assert_in_sync()


def test_across_loop_passes_each_pass_reads_the_same(tmp_path, song):
    song, lyrics = song
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.mark_section(12.0, 16.0)
        qa.set("loop_box", True)
        qa.start_take()
        watch = Watch(qa, lyrics)
        watch.run(1)
        qa.wait_until(lambda: (qa.pass_index() or 0) >= 1, timeout_s=30)
        first = qa.pass_index()
        while qa.pass_index() < first + 3:     # three whole Passes, Lead-ins and wraps included
            watch.run(0.5)
        qa.stop_take()
    watch.assert_in_sync()


def test_a_replay_shows_the_lines_where_the_replayed_take_heard_them(tmp_path, song):
    song, lyrics = song
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.start_take()
        qa.wait(9)
        qa.stop_take()
        take_id = qa.takes()[-1]["id"]
        with np.load(tmp_path / "takes" / f"{take_id}.npz") as z:
            t = z["t"]
        heard = np.array([np.nan if s is None else s for s in saved_clock_times(tmp_path, take_id)])
        ok = np.isfinite(heard)
        qa.window.replay_take(take_id)                 # no sound: the replayed Take's own clock is the song heard
        assert qa.replaying, qa.summary()
        checked, bad = 0, []

        def now_line():
            qa.window.tick()                           # the replay clock and its now-line are read in the same tick
            return qa.plot_data()["now"]               # the voice time under the now-line (no pause: view = voice)

        # A replay runs on the wall clock, whatever time_scale is, so the checks are at fixed replay times instead: each
        # waits until the replay has reached it and compares the row with the song at the now-line of that same tick.
        for at in np.arange(t[ok][0] + 0.3, t[ok][-1] - 0.5, CHECK_EVERY_S):
            qa.wait_until(lambda: not qa.replaying or now_line() >= at, timeout_s=60)
            if not qa.replaying:
                break
            now = qa.plot_data()["now"]
            song_s = float(np.interp(now, t[ok], heard[ok]))
            shown = qa.lyrics_shown()
            checked += 1
            if not in_sync(lyrics, shown, song_s):
                bad.append((round(now, 2), round(song_s, 2), shown["line"], due(lyrics, song_s)))
    assert checked > 0
    assert not bad, bad[:8]


def test_a_row_that_drifts_is_caught(tmp_path, song, monkeypatch):
    """The check has teeth: the same full play with the row fed a song clock 1 % fast (0.4 s off by the end) fails."""
    song, lyrics = song
    show_at = lyrics_view.LyricsStrip.show_at

    def drifting(self, song_s):
        show_at(self, song_s * 1.01)

    monkeypatch.setattr(lyrics_view.LyricsStrip, "show_at", drifting)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        open_song(qa, song)
        qa.start_take()
        watch = Watch(qa, lyrics)
        watch.to_the_end()
    assert watch.checked > 0
    assert watch.bad and min(bad[1] for bad in watch.bad) > 25.0     # right at the start, off later
