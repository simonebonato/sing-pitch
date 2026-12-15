"""Quiet dips (review of #97): a short dip in the reference is left Unscored only where the separated vocal is really
quiet there (20 dB or more under the singing around it), never because of a Lyrics Word gap alone: the aligner ends a
word at its last letter, so a Word gap is mostly a held vowel or a consonant, sung. A Take records scoring version 3;
a Take saved with version 2 (Word gaps) replays and re-scores with its own stretches. Melody seam (arrays, a song in a
library) and the QA driver; the lines and the vocals are made up."""
import numpy as np
import pytest
import soundfile as sf
from app_speed import APP_SPEED
from audio import SR, harmonic, quiet
from frames import hz_at
from melody_helpers import library_song, reference_line
from qa_helpers import LEAD_S, singing_song
from test_melody_filled_frames import line_with_gap

from sing_pitch.library.library import REFERENCE, VOCALS, save_reference
from sing_pitch.library.ports import ReferenceLine
from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA
from sing_pitch.reference import Melody
from sing_pitch.reference.melody import scored_mask
from sing_pitch.reference.vocal_level import vocal_level_of_song
from sing_pitch.take_store import rescore_take, saved_reference

SINGING_DB = -10.0


def dip_line(dip_frames=20):
    """A 0.5 s note, `dip_frames` unreliable frames (50 to 50 + dip_frames, from 0.50 s), another 0.5 s note."""
    return line_with_gap(dip_frames, 440.0, second_cents=0.0)[0]


def level(line, quiet_from=None, quiet_to=None, under_db=30.0):
    """The vocal's level at each frame of the line: SINGING_DB, and under_db lower between frames quiet_from and quiet_to."""
    db = np.full(len(line.t), SINGING_DB)
    if quiet_from is not None:
        db[quiet_from:quiet_to] -= under_db
    return db


# --- Melody: the scored mask -------------------------------------------------------------------------------------------
def test_a_short_dip_where_the_vocal_is_quiet_is_an_unscored_stretch():
    line = dip_line(20)
    mask = scored_mask(line, vocal_db=level(line, 50, 70))
    assert not mask[50:70].any()
    assert mask[:50].all() and mask[70:].all()                    # the notes either side stay scored


def test_a_short_dip_where_the_vocal_goes_on_stays_scored_word_gap_or_not():
    line = dip_line(20)
    loud = level(line, 50, 70, under_db=8.0)                     # a consonant: some dB down, not silence
    assert scored_mask(line, vocal_db=loud)[50:70].all()
    assert Melody(line, "s", vocal_db=loud).scored[50:70].all()


def test_only_the_quiet_part_of_a_dip_is_unscored_and_a_quiet_moment_under_50_ms_is_not():
    line = dip_line(25)                                          # dip 50 to 75
    mask = scored_mask(line, vocal_db=level(line, 55, 70))
    assert not mask[55:70].any() and mask[50:55].all() and mask[70:75].all()
    assert scored_mask(line, vocal_db=level(line, 60, 64))[50:75].all()      # 40 ms of quiet: a stop consonant


def test_the_quiet_is_measured_against_the_singing_around_it_not_an_absolute_level():
    line = dip_line(20)
    soft = level(line, 50, 70) - 40.0                            # a soft song: singing at -50 dB, the pause at -80
    assert not scored_mask(line, vocal_db=soft)[50:70].any()
    flat = np.full(len(line.t), -120.0)                          # a silent vocal everywhere: nothing to be quieter than
    assert scored_mask(line, vocal_db=flat)[50:70].all()


def test_a_reliable_frame_is_never_unscored_by_the_vocal_level():
    line = reference_line([(0.0, 1.0)])
    assert scored_mask(line, vocal_db=level(line, 20, 80)).all()


def test_no_vocal_level_is_the_mask_of_before_exactly():
    rng = np.random.default_rng(3)
    line = reference_line([(0.0, 6.0)])
    conf = np.where(rng.random(len(line.t)) < 0.3, 0.05, 0.9).astype(np.float32)
    line = type(line)(line.t, line.hz, conf)
    assert (scored_mask(line, vocal_db=None) == scored_mask(line)).all()


def test_notes_mode_keeps_the_stretch():
    line = dip_line(20)
    melody = Melody(line, "s", vocal_db=level(line, 50, 70))
    assert melody.unscored_spans() and melody.notes(0.1).unscored_spans() == melody.unscored_spans()
    assert melody.notes(0.1).notes(0.2).unscored_spans() == melody.unscored_spans()


# --- a song: the vocal level and the scoring versions -------------------------------------------------------------------
def song_with_a_quiet_dip(home, sung_in_the_dip=False):
    """A song whose line has a 0.2 s dip between two 0.5 s notes (LEAD_S + 0.5 to + 0.7) and whose vocal is silent in
    the dip (sung_in_the_dip: goes on 6 dB down, a consonant with no pitch); its Lyrics put a Word gap over the dip."""
    song = singing_song(home, notes=[(-500, 1.2)], tail_s=1.0)
    line = dip_line(20)
    save_reference(song.dir / REFERENCE, ReferenceLine((line.t + LEAD_S).astype(np.float32), line.hz, line.confidence))
    note = harmonic(hz_at(-500), 0.5)
    dip = harmonic(hz_at(-500), 0.2, amp=0.15) if sung_in_the_dip else quiet(0.2)
    vocal = np.concatenate([quiet(LEAD_S), note, dip, note, quiet(1.0)])
    sf.write(str(song.dir / VOCALS), np.stack([vocal, vocal], axis=1), SR)
    words = [LyricWord("one", LEAD_S, LEAD_S + 0.45), LyricWord("two", LEAD_S + 0.75, LEAD_S + 1.2)]
    store.save(song.dir, Lyrics([LyricLine("one two", words, LEAD_S, LEAD_S + 1.2, False, -1.0, False)],
                                "file", {}, "fake", "2026-12-15", "ok"))
    return song


def test_a_song_cuts_its_stretches_by_its_vocal_level_and_old_versions_as_they_were(tmp_path):
    song = song_with_a_quiet_dip(tmp_path)
    now = Melody.from_song(song)
    assert now.scoring_version == 3
    assert not now.scored[52:68].any()                           # the silent dip
    assert now.scored[:50].all() and now.scored[70:].all()
    assert Melody.from_song(song, 1).scored[50:70].all()         # version 1: every short dip filled


def test_a_word_gap_where_the_vocal_goes_on_stays_scored_and_a_version_2_take_keeps_its_stretch(tmp_path):
    song = song_with_a_quiet_dip(tmp_path, sung_in_the_dip=True)
    assert Melody.from_song(song).scored[50:70].all()            # sung: scored, Word gap or not
    assert not Melody.from_song(song, 2).scored[52:68].any()     # what version 2 (Word gaps) cut, kept for its Takes


def test_the_vocal_level_is_read_once_and_again_when_the_vocal_changes(tmp_path, monkeypatch):
    from sing_pitch.reference import vocal_level

    song = song_with_a_quiet_dip(tmp_path)
    calls = []
    real = vocal_level.vocal_level

    def counting(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(vocal_level, "vocal_level", counting)
    first = vocal_level_of_song(song.dir)
    assert np.array_equal(vocal_level_of_song(song.dir), first) and len(calls) == 1
    t = np.arange(len(first)) * vocal_level.HOP_S
    assert first[(t > LEAD_S + 0.55) & (t < LEAD_S + 0.65)].max() < first[(t > LEAD_S + 0.1) & (t < LEAD_S + 0.4)].min() - 40
    sf.write(str(song.dir / VOCALS), np.zeros((SR, 2), np.float32), SR)
    vocal_level_of_song(song.dir)
    assert len(calls) == 2


def test_a_song_whose_vocal_cannot_be_read_scores_as_before(tmp_path):
    song = library_song(tmp_path, dip_line(20), seconds=3.0)
    (song.dir / VOCALS).unlink()
    assert len(vocal_level_of_song(song.dir)) == 0
    assert Melody.from_song(song).scored[50:70].all()


# --- the window and the Take store ---------------------------------------------------------------------------------------
def test_the_preview_greys_the_quiet_dip_a_take_records_version_3_and_its_replay_keeps_it(tmp_path):
    song = song_with_a_quiet_dip(tmp_path)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        (a, b), = qa.window._idle_melody.unscored_spans()[-1:]
        assert a == pytest.approx(LEAD_S + 0.5, abs=0.02) and b == pytest.approx(LEAD_S + 0.7, abs=0.02)
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.song_position() or 0) > 1.0, timeout_s=20)
        qa.stop_take()
        row = qa.takes()[-1]
    assert row["scoring_version"] == "3"
    assert not saved_reference(tmp_path, row["id"]).scored[52:68].any()
    assert rescore_take(tmp_path, row["id"]).summary is not None
