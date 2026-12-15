"""Note starts from the voice itself (#95): onsets, the new attacks in the separated vocal, give the Notes bars their cuts
where the song has no Lyrics and inside words the Lyrics do not split. Synthetic audio only: tones with a re-attack are
made here, and no song's audio or text is in the repo."""
import numpy as np
import pytest
import soundfile as sf
from app_speed import APP_SPEED
from audio import SR, harmonic, noise, quiet
from frames import hz_at
from melody_helpers import reference_line
from qa_helpers import LEAD_S, singing_song
from test_note_starts import ZOMBIE, drawn_bars, lyrics_with

from sing_pitch.library.library import VOCALS
from sing_pitch.lyrics import store
from sing_pitch.lyrics.note_starts import note_starts, note_starts_from, with_voice
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.qa import QA
from sing_pitch.reference import Melody, onsets
from sing_pitch.reference.onsets import detect_onsets, onsets_of_song
from sing_pitch.take_store import saved_reference

PITCH = hz_at(-500)


def attacks(times, seconds, hz=PITCH, dip_s=0.05, dip_gain=0.03, lead_s=LEAD_S):
    """A vocal that sings one steady pitch and is re-attacked at each of `times` (song time): the level drops to
    `dip_gain` for `dip_s` just before the attack and comes back, as a singer's "do, do, do" does."""
    tone = harmonic(hz, seconds)
    env = np.ones(len(tone), np.float32)
    for t in times:
        a = round((t - lead_s - dip_s) * SR)
        if a > 0:
            env[a:a + round(dip_s * SR)] = dip_gain
    return np.concatenate([quiet(lead_s), tone * env, quiet(0.5)])


def near(found, expected, tol=0.05):
    return len(found) == len(expected) and bool(np.all(np.abs(np.asarray(found) - np.asarray(expected)) <= tol))


# --- the detector: new attacks in a vocal ---------------------------------------------------------------------------
def test_three_re_attacked_notes_on_one_pitch_have_three_onsets():
    found = detect_onsets(attacks([0.5, 1.0, 1.5], 1.5), SR)
    assert near(found, [0.5, 1.0, 1.5])


def test_a_held_note_has_one_onset_even_with_vibrato():
    t = np.arange(round(2.0 * SR)) / SR
    hz = PITCH * 2 ** (0.5 * np.sin(2 * np.pi * 5.5 * t) / 12)           # +-50 cents at 5.5 Hz
    phase = 2 * np.pi * np.cumsum(hz) / SR
    held = (0.3 * sum(np.sin(k * phase) / k for k in range(1, 15)) / 2).astype(np.float32)
    assert near(detect_onsets(np.concatenate([quiet(LEAD_S), held, quiet(0.5)]), SR), [LEAD_S], tol=0.06)


def test_silence_and_a_decaying_tail_have_no_onsets():
    assert len(detect_onsets(quiet(3.0), SR)) == 0
    tail = harmonic(PITCH, 1.5) * np.exp(-np.arange(round(1.5 * SR)) / SR * 4).astype(np.float32)
    assert near(detect_onsets(np.concatenate([quiet(0.5), tail, quiet(0.5)]), SR), [0.5], tol=0.06)   # the attack only


def test_steady_background_noise_has_no_onsets_and_does_not_hide_a_note():
    assert len(detect_onsets(noise(10.0), SR)) == 0
    sung = np.concatenate([quiet(LEAD_S), harmonic(PITCH, 1.0), quiet(0.5)])
    assert near(detect_onsets(sung + noise(2.0), SR), [LEAD_S], tol=0.06)


def test_the_onset_time_does_not_depend_on_the_sample_rate():
    a = detect_onsets(attacks([0.5, 1.0], 1.0), SR)
    x = attacks([0.5, 1.0], 1.0)
    b = detect_onsets(x[::2], SR // 2)                                    # the same sound at half the rate
    assert len(a) == len(b) == 2 and np.allclose(a, b, atol=0.03)


def test_stereo_is_read_as_its_mean_and_the_answer_is_sorted_float64():
    x = attacks([0.5, 1.0], 1.0)
    found = detect_onsets(np.stack([x, x], axis=1), SR)
    assert found.dtype == np.float64 and list(found) == sorted(found)


# --- Melody: the onsets are the note starts of a song without Lyrics -----------------------------------------------------
def test_a_song_without_lyrics_gets_three_bars_from_three_re_attacks_on_one_pitch():
    starts = detect_onsets(attacks([0.5, 1.0, 1.5], 1.5), SR)
    line = reference_line(ZOMBIE)
    assert len(Melody(line, "s").notes(0.1).note_list) == 1                   # pitch alone: one bar
    assert len(Melody(line, "s").notes(0.1, note_starts=starts).note_list) == 3


# --- the cache: computed once per song, never stale ----------------------------------------------------------------------
@pytest.fixture
def counting(monkeypatch):
    calls = []
    real = onsets.detect_onsets

    def counted(samples, sr):
        calls.append(len(samples))
        return real(samples, sr)
    monkeypatch.setattr(onsets, "detect_onsets", counted)
    return calls


def test_onsets_are_computed_once_per_song_and_read_from_the_cache_after(tmp_path, counting):
    song = singing_song(tmp_path, notes=ZOMBIE, title="Cache Song")
    first = onsets_of_song(song.dir)
    assert len(counting) == 1 and (song.dir / onsets.ONSETS).exists()
    assert np.array_equal(onsets_of_song(song.dir), first) and len(counting) == 1


def test_a_changed_vocal_or_a_damaged_cache_is_computed_again(tmp_path, counting):
    song = singing_song(tmp_path, notes=ZOMBIE, title="Stale Song")
    onsets_of_song(song.dir)
    sf.write(str(song.dir / VOCALS), attacks([0.5, 1.0, 1.5], 1.5), SR)       # another vocal in the same folder
    assert near(onsets_of_song(song.dir), [0.5, 1.0, 1.5]) and len(counting) == 2
    (song.dir / onsets.ONSETS).write_bytes(b"not an npz")
    assert near(onsets_of_song(song.dir), [0.5, 1.0, 1.5]) and len(counting) == 3


def test_a_song_whose_vocal_cannot_be_read_has_no_onsets(tmp_path):
    song = singing_song(tmp_path, notes=ZOMBIE, title="Broken Song")
    (song.dir / VOCALS).write_bytes(b"")
    assert len(onsets_of_song(song.dir)) == 0


# --- with Lyrics: the Lyrics' starts are kept, onsets only add cuts inside words ------------------------------------------
def words(*spans):
    return [LyricWord(f"w{i}", a, b) for i, (a, b) in enumerate(spans)]


def test_without_lyrics_every_onset_is_a_note_start():
    starts, source = with_voice(None, np.array([1.0, 2.0]))
    assert list(starts) == [1.0, 2.0] and source == "voice"
    assert with_voice(None, np.zeros(0))[1] == ""


def test_an_onset_at_a_word_start_is_the_words_start_not_a_second_cut():
    lyrics = lyrics_with(words((1.0, 1.6), (2.0, 2.6)))
    starts, source = with_voice(lyrics, np.array([1.04, 1.97, 2.0]))
    assert list(starts) == [1.0, 2.0] and source == "lyrics"


def test_an_onset_inside_a_word_adds_a_cut_and_the_source_says_so():
    lyrics = lyrics_with(words((1.0, 2.0), (2.5, 3.0)))
    starts, source = with_voice(lyrics, np.array([1.0, 1.5, 2.5]))
    assert list(starts) == [1.0, 1.5, 2.5] and source == "lyrics+voice"


def test_an_onset_between_two_words_of_a_known_line_is_not_a_cut():
    lyrics = lyrics_with(words((1.0, 1.5), (2.5, 3.0)))             # the singer is silent 1.5-2.5, the Lyrics say so
    starts, source = with_voice(lyrics, np.array([1.8]))
    assert list(starts) == [1.0, 2.5] and source == "lyrics"


def test_where_the_lyrics_do_not_know_the_voice_alone_decides():
    doubtful = LyricLine("x", words((5.0, 6.0)), 5.0, 6.0, False, -9.0, True)
    skipped = LyricLine("y", [], None, None, True, None, False)
    known = lyrics_with(words((1.0, 2.0))).lines[0]
    lyrics = Lyrics([known, doubtful, skipped], "file", {"name": "t"}, "test", "2026-12-15T00:00:00", "ok")
    starts, source = with_voice(lyrics, np.array([0.2, 1.5, 5.5, 20.0]))
    assert list(starts) == [0.2, 1.0, 1.5, 5.5, 20.0] and source == "lyrics+voice"
    assert with_voice(None, np.array([0.2]))[0].tolist() == [0.2]


def test_a_mismatched_lyrics_is_no_lyrics():
    lyrics = lyrics_with(words((1.0, 2.0)))
    lyrics = Lyrics(lyrics.lines, "file", {"name": "t"}, "test", "2026-12-15T00:00:00", "mismatch")
    assert with_voice(lyrics, np.array([1.5]))[1] == "voice" and note_starts(lyrics).size == 0


# --- an old Take replays with the starts it was scored with --------------------------------------------------------------
def test_a_saved_source_rebuilds_the_note_starts_the_take_was_cut_at(tmp_path):
    song = reattacked_song(tmp_path, title="Replay Song")
    store.save(song.dir, lyrics_with([LyricWord("zombie", LEAD_S, LEAD_S + 1.4)]))
    assert note_starts_from(song.dir, "lyrics").tolist() == [LEAD_S]                   # a Take of #93: the Lyrics alone
    assert near(note_starts_from(song.dir, "voice"), [0.5, 1.0, 1.5])                    # the vocal's onsets, Lyrics or not
    assert near(note_starts_from(song.dir, "lyrics+voice"), [0.5, 1.0, 1.5])             # lyrics start 0.5 is the first onset
    assert len(note_starts_from(song.dir, "")) == 0                                      # pitch alone: an old Take


# --- the window --------------------------------------------------------------------------------------------------------------
def reattacked_song(home, title="Reattack Song", times=(0.5, 1.0, 1.5)):
    song = singing_song(home, notes=ZOMBIE, title=title, tail_s=1.0)
    sf.write(str(song.dir / VOCALS), np.stack([attacks(times, 1.5)] * 2, axis=1), SR)
    return song


def test_a_song_without_lyrics_shows_three_bars_and_a_take_replays_them(tmp_path):
    song = reattacked_song(tmp_path)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("notes_box", True)
        w = qa.window
        assert len(w._idle_melody.note_list) == 3 and drawn_bars(qa) == 3
        qa.set("notes_box", False)
        assert drawn_bars(qa) == 1
        qa.set("notes_box", True)
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.scored_position() or 0) > LEAD_S + 1.5 + 0.3, timeout_s=20)
        qa.stop_take()
        row = qa.takes()[-1]
        assert row["note_starts"] == "voice"
        assert len(saved_reference(tmp_path, row["id"]).note_list) == 3


def test_a_take_of_a_song_with_lyrics_keeps_the_lyrics_starts_and_adds_the_onsets_inside_a_word(tmp_path):
    song = reattacked_song(tmp_path, title="Word Song")
    store.save(song.dir, lyrics_with([LyricWord("zombie", LEAD_S, LEAD_S + 1.4)]))      # one word, sung on three attacks
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("notes_box", True)
        assert len(qa.window._idle_melody.note_list) == 3
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.scored_position() or 0) > LEAD_S + 1.5 + 0.3, timeout_s=20)
        qa.stop_take()
        row = qa.takes()[-1]
        assert row["note_starts"] == "lyrics+voice"
        assert len(saved_reference(tmp_path, row["id"]).note_list) == 3


def test_the_onsets_are_never_computed_while_singing(tmp_path, counting):
    song = reattacked_song(tmp_path, title="Quiet Song")
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("notes_box", True)
        assert len(counting) == 1                                  # the preview computed them, once, with nobody singing
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.scored_position() or 0) > 0.5, timeout_s=20)
        assert not qa.widget("note_length_slider").isEnabled()      # the bars cannot be changed mid-Take: no new detection
        qa.wait_until(lambda: (qa.scored_position() or 0) > 1.0, timeout_s=20)
        qa.stop_take()
        assert len(counting) == 1
        qa.start_take()                                            # the next Start reads the cache, it does not detect again
        qa.wait_until(lambda: (qa.scored_position() or 0) > 0.3, timeout_s=20)
        qa.stop_take()
        assert len(counting) == 1
