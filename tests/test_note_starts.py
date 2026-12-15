"""Notes mode bars cut at note starts (#93): the song's Lyrics give the times where the singer starts a new word or
syllable, and Melody's Notes segmentation takes them as `note_starts`, a sorted array of song times. A cut is allowed at
a note start even where the pitch does not change. No model and no network: the letter log-probabilities, the lines and
the songs are made up."""
import json

import numpy as np
import pytest
from app_speed import APP_SPEED
from melody_helpers import reference_line
from qa_helpers import LEAD_S, singing_song
from test_lyrics import FRAMES_PER_LETTER, VOCAB, sung

from sing_pitch.lyrics import store
from sing_pitch.lyrics.align import HOP_S
from sing_pitch.lyrics.build import build
from sing_pitch.lyrics.note_starts import note_starts
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.lyrics.syllables import syllable_starts
from sing_pitch.qa import QA
from sing_pitch.reference import Melody
from sing_pitch.take_store import saved_reference

E4 = 64
ZOMBIE = [(-500, 1.5)]                                   # one pitch held for 1.5 s: three syllables sung on it


def spans(notes_melody):
    """(first frame, last frame + 1, semitone) of each bar."""
    return [(n.start, n.end, n.midi) for n in notes_melody.note_list]


# --- Melody: the note starts are one input of the Notes segmentation ----------------------------------------------------
def test_three_syllable_starts_on_one_pitch_give_three_bars():
    bars = Melody(reference_line(ZOMBIE), "s").notes(0.1, note_starts=np.array([0.5, 1.0]))
    assert spans(bars) == [(0, 50, E4), (50, 100, E4), (100, 150, E4)]


def test_the_same_line_with_no_note_starts_gives_todays_bars_exactly():
    line = reference_line([(-500, 0.5), (-400, 0.05), (-500, 0.5), (-200, 0.6)])
    today = Melody(line, "s").notes(0.2)
    assert spans(Melody(line, "s").notes(0.2, note_starts=np.array([]))) == spans(today)
    assert spans(Melody(line, "s").notes(0.2, note_starts=None)) == spans(today)
    assert spans(Melody(reference_line(ZOMBIE), "s").notes(0.1)) == [(0, 150, E4)]


def test_three_rising_notes_inside_one_word_stay_three_bars():
    line = reference_line([(-500, 0.5), (-400, 0.5), (-300, 0.5)])
    bars = Melody(line, "s").notes(0.1, note_starts=np.array([0.0]))        # one word start, at the first note
    assert [n.midi for n in bars.note_list] == [64, 65, 66]


def test_a_note_start_a_little_off_the_pitch_change_leaves_the_bar_where_the_pitch_changed():
    line = reference_line([(-500, 0.5), (-200, 0.5)])
    for start in (0.46, 0.54):                           # the aligner hears the new word 40 ms early or late
        bars = Melody(line, "s").notes(0.1, note_starts=np.array([start]))
        assert spans(bars) == [(0, 50, E4), (50, 100, 67)]


def test_a_note_start_closer_to_the_last_one_than_the_minimum_note_length_is_not_a_bar():
    bars = Melody(reference_line(ZOMBIE), "s").notes(0.3, note_starts=np.array([0.5, 0.6, 1.0]))
    assert spans(bars) == [(0, 60, E4), (60, 100, E4), (100, 150, E4)]       # 0.5-0.6 is a blip: joins the bar before


def test_note_starts_outside_the_singing_or_in_a_pause_cut_nothing():
    line = reference_line([(-500, 0.6), (-200, 0.6)], gap=1.0)                 # two Phrases, a 1 s pause between
    bars = Melody(line, "s").notes(0.1, note_starts=np.array([-3.0, 0.0, 0.9, 1.6, 99.0]))
    assert [n.midi for n in bars.note_list] == [E4, 67]


def test_the_note_starts_are_sorted_and_deduplicated_by_the_melody_and_part_of_the_cache_key():
    m = Melody(reference_line(ZOMBIE), "song")
    a = m.notes(0.1, note_starts=np.array([1.0, 0.5, 0.5]))
    assert spans(a) == spans(m.notes(0.1, note_starts=np.array([0.5, 1.0])))
    assert a.note_list is m.notes(0.1, note_starts=np.array([0.5, 1.0])).note_list      # the cache
    assert m.notes(0.1, note_starts=np.array([0.5])).note_list is not a.note_list
    assert m.notes(0.1).note_list != a.note_list
    assert np.array_equal(a.note_starts, [0.5, 1.0])


def test_a_notes_melody_keeps_its_note_starts_when_the_length_changes():
    m = Melody(reference_line(ZOMBIE), "s")
    bars = m.notes(0.1, note_starts=np.array([0.5, 1.0]))
    assert len(bars.at_length(0.2).note_list) == 3
    assert len(bars.notes(0.2).note_list) == 1                                 # None = no note starts, as on a Melody
    assert len(bars.notes(0.2, note_starts=np.array([])).note_list) == 1


def test_one_note_per_phrase_stays_one_note_whatever_the_starts():
    from sing_pitch.reference.notes import PER_PHRASE

    assert len(Melody(reference_line(ZOMBIE), "s").notes(PER_PHRASE, note_starts=np.array([0.5, 1.0])).note_list) == 1


# --- the Lyrics file: syllable starts, a new format version, old files still read -------------------------------------
def lyrics_with(words, **kw):
    lines = [LyricLine(" ".join(w.text for w in words), words, words[0].start_s, words[-1].end_s, False, -1.0, False)]
    return Lyrics(lines, "file", {"name": "t"}, "test", "2026-12-15T00:00:00", "ok", **kw)


def test_syllable_starts_survive_a_save_and_a_load(tmp_path):
    lyr = lyrics_with([LyricWord("zombie", 1.0, 1.9, (1.0, 1.5)), LyricWord("yes", 2.0, 2.3, (2.0,))])
    store.save(tmp_path, lyr)
    assert json.loads((tmp_path / store.LYRICS).read_text())["format"] == 2
    assert store.load(tmp_path) == lyr


def test_a_lyrics_file_of_the_old_format_still_loads_and_gives_word_starts_only(tmp_path):
    old = {"format": 1, "source": "lrclib", "source_ref": {}, "aligner": "mms", "created_at": "x", "verdict": "ok",
           "lines": [{"text": "the zombie now", "start_s": 1.0, "end_s": 3.0, "skipped": False, "confidence": -1.0,
                      "doubtful": False,
                      "words": [{"text": "the", "start_s": 1.0, "end_s": 1.3}, {"text": "zombie", "start_s": 1.5,
                                                                              "end_s": 2.3},
                                {"text": "now", "start_s": 2.5, "end_s": 3.0}]}]}
    (tmp_path / store.LYRICS).write_text(json.dumps(old))
    lyr = store.load(tmp_path)
    assert lyr is not None and lyr.lines[0].words[1].syllable_starts_s == ()
    assert list(note_starts(lyr)) == [1.0, 1.5, 2.5]
    (tmp_path / store.LYRICS).write_text(json.dumps({**old, "format": 99}))
    assert store.load(tmp_path) is None                       # a format this version does not know is still refused


def test_note_starts_are_the_syllable_starts_where_known_else_the_word_start_sorted():
    words = [LyricWord("the", 1.0, 1.3), LyricWord("zombie", 1.5, 2.3, (1.5, 2.0)), LyricWord("now", 2.5, 3.0, (2.5,))]
    assert list(note_starts(lyrics_with(words))) == [1.0, 1.5, 2.0, 2.5]


def test_skipped_doubtful_and_mismatched_lines_give_no_note_starts():
    ok = LyricLine("a", [LyricWord("a", 1.0, 1.2)], 1.0, 1.2, False, -1.0, False)
    skipped = LyricLine("b", [LyricWord("b", None, None)], None, None, True, None, False)
    doubtful = LyricLine("c", [LyricWord("c", 3.0, 3.2)], 3.0, 3.2, False, -9.0, True)
    lyr = Lyrics([ok, skipped, doubtful], "file", {}, "t", "x", "ok")
    assert list(note_starts(lyr)) == [1.0]
    assert len(note_starts(Lyrics([ok], "file", {}, "t", "x", "mismatch"))) == 0


def test_moving_lines_in_the_editor_moves_their_syllable_starts_too():
    from sing_pitch.lyrics import edit

    lyr = lyrics_with([LyricWord("zombie", 1.0, 1.9, (1.0, 1.5))])
    assert list(note_starts(edit.shift(lyr, [0], 0.5))) == [1.5, 2.0]


# --- syllables ------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("word, expected", [
    ("zombie", ["zom", "bie"]), ("love", ["love"]), ("the", ["the"]), ("yesterday", ["yes", "ter", "day"]),
    ("beautiful", ["beau", "ti", "ful"]), ("quando", ["quan", "do"]), ("don't", ["don't"]), ("loved", ["loved"]),
    ("wanted", ["wan", "ted"]), ("hurts", ["hurts"]), ("melody", ["me", "lo", "dy"]), ("people", ["peo", "ple"]), ("smile", ["smile"]),
    ("a", ["a"]), ("hmm", ["hmm"]),
])
def test_syllables_of_english_words(word, expected):
    cut = syllable_starts(word)
    assert [word[a:b] for a, b in zip(cut, cut[1:] + [len(word)])] == expected


def test_italian_words_keep_their_final_vowel_as_a_syllable():
    cut = syllable_starts("amore", silent_e=False)
    assert [("amore")[a:b] for a, b in zip(cut, cut[1:] + [5])] == ["a", "mo", "re"]


# --- the aligner places the letters, the syllables take their times from them -------------------------------------------
def test_a_words_syllable_starts_are_the_times_of_the_letters_the_aligner_placed():
    text = "the zombie now"
    logp = sung([(10, text)], frames=10 + FRAMES_PER_LETTER * 12 + 20)
    out = build([text], logp, VOCAB, source="file", source_ref={}, aligner="test")
    the, zombie, now = out.lines[0].words
    letter = FRAMES_PER_LETTER * HOP_S                    # 0.1 s a letter
    assert the.start_s == pytest.approx(10 * HOP_S, abs=0.03)
    # z-o-m-b-i-e: the second syllable "bie" starts at the 4th letter
    assert zombie.syllable_starts_s[0] == zombie.start_s
    assert zombie.syllable_starts_s[1] - zombie.start_s == pytest.approx(3 * letter, abs=0.03)
    assert len(now.syllable_starts_s) == 1 and now.syllable_starts_s[0] == now.start_s


# --- the window: bars drawn, verdicts, replays ---------------------------------------------------------------------------
def three_word_song(home):
    song = singing_song(home, notes=ZOMBIE, tail_s=1.0)
    words = [LyricWord("one", LEAD_S, LEAD_S + 0.4), LyricWord("two", LEAD_S + 0.5, LEAD_S + 0.9),
             LyricWord("three", LEAD_S + 1.0, LEAD_S + 1.4)]
    store.save(song.dir, lyrics_with(words))
    return song


def drawn_bars(qa) -> int:
    """Runs of the reference line drawn on the plot (the line breaks between bars)."""
    _, y = qa.window._ref_curve.getData()
    finite = np.isfinite(np.asarray(y, float))
    return int(finite[0]) + int((finite[1:] & ~finite[:-1]).sum())


def test_the_bars_drawn_are_the_melodys_notes_and_each_has_one_verdict(tmp_path):
    song = three_word_song(tmp_path)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("notes_box", True)
        w = qa.window
        assert len(w._idle_melody.note_list) == 3 and drawn_bars(qa) == 3
        assert len(w._idle_melody.note_starts) == 3
        qa.set("notes_box", False)
        assert drawn_bars(qa) == 1
        qa.set("notes_box", True)
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.scored_position() or 0) > LEAD_S + 1.5 + 0.3, timeout_s=20)
        qa.wait_until(lambda: len(w._verdicts) == 3, timeout_s=20)
        assert set(w._verdicts) == {0, 1, 2}
        qa.stop_take()
        row = qa.takes()[-1]
        assert row["note_starts"] == "lyrics"
        assert len(saved_reference(tmp_path, row["id"]).note_list) == 3      # a replay or re-score has the same bars


def test_a_song_without_lyrics_and_one_held_note_keeps_one_bar_and_a_take_records_the_voice_as_its_source(tmp_path):
    song = singing_song(tmp_path, notes=ZOMBIE, tail_s=1.0)
    with QA(tmp_path, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("notes_box", True)
        assert len(qa.window._idle_melody.note_list) == 1 and drawn_bars(qa) == 1
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.scored_position() or 0) > 1.0, timeout_s=20)
        qa.stop_take()
        assert qa.takes()[-1]["note_starts"] == "voice"      # since #95 the vocal's onsets are the note starts: one attack
