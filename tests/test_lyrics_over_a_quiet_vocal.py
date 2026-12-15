"""A Lyrics word is not kept lit over an instrumental gap (#110). The aligner places a word's start, and the row lights
the last word started, so a word followed by a long gap in the singing stayed lit through it (13 s in one song). Once
the song's separated vocal has been quiet (the Quiet dip measure: 20 dB or more under the song's singing) for more than
a second, the row treats it as a pause: nothing lit, the line still to be sung shown dim when it is due within 4 s.
Melody seam (made-up arrays) and the QA driver (a made-up song)."""
import numpy as np
import pytest
import soundfile as sf
from app_speed import APP_SPEED
from audio import SR, harmonic, quiet
from frames import hz_at
from melody_helpers import reference_line
from qa_helpers import singing_song

from sing_pitch.library.library import REFERENCE, VOCALS, save_reference
from sing_pitch.library.ports import ReferenceLine
from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA
from sing_pitch.reference import Melody

SINGING_DB = -10.0


def gap_line(sung_s=2.0, gap_s=6.0, again_s=2.0):
    """A line sung for sung_s, nothing for gap_s (no frames the extractor trusts), sung again for again_s."""
    line = reference_line([(0.0, sung_s), (0.0, gap_s), (300.0, again_s)])
    conf = np.asarray(line.confidence).copy()
    conf[round(sung_s / 0.01):round((sung_s + gap_s) / 0.01)] = 0.05
    return ReferenceLine(line.t, line.hz, conf)


# --- Melody: where the vocal is quiet -------------------------------------------------------------------------------------
def test_a_long_stretch_where_the_vocal_is_quiet_is_a_quiet_span():
    line = gap_line()
    db = np.full(len(line.t), SINGING_DB)
    db[200:800] = SINGING_DB - 40.0                                  # 2.0 to 8.0 s: an instrumental gap
    spans = Melody(line, "s", vocal_db=db).quiet_spans()
    assert len(spans) == 1
    assert spans[0] == pytest.approx((2.0, 8.0), abs=0.011)


def test_soft_singing_is_not_quiet_and_quiet_is_measured_against_the_songs_singing():
    line = gap_line()
    soft = np.full(len(line.t), SINGING_DB)
    soft[200:800] = SINGING_DB - 12.0                                # sung softly (a held note, a hum): not quiet
    assert Melody(line, "s", vocal_db=soft).quiet_spans() == []
    quiet_song = np.full(len(line.t), SINGING_DB - 50.0)             # a soft song: singing at -60 dB, the gap at -90
    quiet_song[200:800] -= 30.0
    assert len(Melody(line, "s", vocal_db=quiet_song).quiet_spans()) == 1


def test_a_short_quiet_moment_is_not_a_quiet_span_and_no_vocal_level_gives_none():
    line = gap_line()
    db = np.full(len(line.t), SINGING_DB)
    db[200:260] = SINGING_DB - 40.0                                  # 0.6 s: a breath between words
    assert Melody(line, "s", vocal_db=db).quiet_spans(longer_than_s=1.0) == []
    assert Melody(line, "s").quiet_spans() == []                     # no vocal level (an old Take's Melody)


# --- the Lyrics row, on a made-up song ------------------------------------------------------------------------------------
LEAD = 0.5
A, B, C = (LEAD, LEAD + 1.0), (LEAD + 1.0, LEAD + 2.0), (LEAD + 8.0, LEAD + 9.0)     # C after a 6 s instrumental gap


def word(text, span, end=None):
    return LyricWord(text, span[0], span[1] - 0.1 if end is None else end)


def line_of(*words):
    return LyricLine(" ".join(w.text for w in words), list(words), words[0].start_s, words[-1].end_s, False, -1.0, False)


def gap_song(home, lines):
    """A song sung at A and B, silent for 6 s, sung again at C (vocal and reference line alike), with these Lyrics."""
    song = singing_song(home, notes=[(-500, 9.0)], tail_s=1.0)
    line = reference_line([(-500, 2.0), (-500, 6.0), (-200, 1.0), (-200, 1.0)])
    t = (np.asarray(line.t) + LEAD).astype(np.float32)
    conf = np.asarray(line.confidence).copy()
    conf[200:800] = 0.05                                             # nothing to trust in the gap
    save_reference(song.dir / REFERENCE, ReferenceLine(t, line.hz, conf))
    vocal = np.concatenate([quiet(LEAD), harmonic(hz_at(-500), 2.0), quiet(6.0), harmonic(hz_at(-200), 1.0),
                            quiet(1.0 + 1.0)])
    sf.write(str(song.dir / VOCALS), np.stack([vocal, vocal], axis=1), SR)
    store.save(song.dir, Lyrics(lines, "file", {"name": "test"}, "test", "2026-12-16T00:00:00", "ok"))
    return song


def browser(home, song):
    qa = QA(home, mic="echo", time_scale=APP_SPEED)
    qa.set("reference_box", "Melody")
    qa.set("song_box", song.meta.title)
    return qa


def shown_at(qa, song_s):
    qa.seek(song_s)
    return qa.lyrics_shown()


def test_a_word_before_a_long_gap_in_the_singing_is_not_lit_through_the_gap(tmp_path):
    song = gap_song(tmp_path, [line_of(word("one", A), word("two", B), word("three", C))])
    with browser(tmp_path, song) as qa:
        assert shown_at(qa, B[0] + 0.5) == dict(line="one two three", word=1, upcoming=False)
        assert shown_at(qa, B[1] + 0.5)["word"] == 1                 # quiet for half a second: still lit
        assert shown_at(qa, B[1] + 1.5)["line"] is None              # quiet for longer: a pause, and "three" is 6 s off
        assert shown_at(qa, C[0] - 3.0) == dict(line="one two three", word=-1, upcoming=True)    # due within 4 s: dim
        assert shown_at(qa, C[0] + 0.2) == dict(line="one two three", word=2, upcoming=False)    # sung again: lit


def test_a_last_word_stretched_over_the_gap_goes_dark_and_the_next_line_comes_up(tmp_path):
    song = gap_song(tmp_path, [line_of(word("one", A), word("two", B, end=C[0] - 0.5)), line_of(word("three", C))])
    with browser(tmp_path, song) as qa:
        assert shown_at(qa, B[0] + 0.5) == dict(line="one two", word=1, upcoming=False)
        assert shown_at(qa, B[1] + 1.5)["line"] is None
        assert shown_at(qa, C[0] - 3.0) == dict(line="three", word=-1, upcoming=True)
        assert shown_at(qa, C[0] + 0.2) == dict(line="three", word=0, upcoming=False)


def test_while_listening_the_row_goes_dark_over_the_gap_too(tmp_path):
    song = gap_song(tmp_path, [line_of(word("one", A), word("two", B), word("three", C))])
    with browser(tmp_path, song) as qa:
        qa.seek(B[0])
        qa.click("listen_button")
        qa.wait_until(lambda: qa.window.timeline.playhead_s >= B[1] + 1.6, timeout_s=60)
        assert qa.lyrics_shown()["line"] is None
        qa.press("Space")
