"""Word gaps (#97, scoring version 2): where the song's Lyrics say no word is sung, a short dip in the reference is not
filled in as an s, t or breath, so it stays an Unscored stretch. A dip inside a word stays scored and a sung frame is
never un-scored. Version 3 (test_quiet_dips.py) no longer uses Word gaps; Takes saved with version 2 replay and re-score
with these stretches, and a Take saved before any version keeps every short dip filled. No model: the lines, the Lyrics
and the songs are made up."""
import csv

import numpy as np
import pytest
from app_speed import APP_SPEED
from melody_helpers import library_song, reference_line
from qa_helpers import LEAD_S, singing_song
from test_melody_filled_frames import line_with_gap

from sing_pitch.library.library import REFERENCE, save_reference
from sing_pitch.library.ports import ReferenceLine
from sing_pitch.lyrics import store
from sing_pitch.lyrics.store import LyricLine, Lyrics, LyricWord
from sing_pitch.lyrics.word_gaps import word_gaps, word_gaps_of_song
from sing_pitch.qa import QA
from sing_pitch.reference import Melody
from sing_pitch.reference.melody import scored_mask
from sing_pitch.take_store import rescore_take, saved_reference, summary_path


def dip_line(dip_frames=20):
    """A 0.5 s note, `dip_frames` unreliable frames (50 to 50 + dip_frames), another 0.5 s note."""
    return line_with_gap(dip_frames, 440.0, second_cents=0.0)[0]


# --- Melody: the scored mask -------------------------------------------------------------------------------------------
def test_a_short_dip_is_filled_today_and_unscored_where_the_lyrics_say_no_word_is_sung():
    line = dip_line(20)                                           # 0.2 s dip, 0.50 to 0.70 s
    assert scored_mask(line)[50:70].all()                         # no word gaps = today's mask
    mask = scored_mask(line, word_gaps=np.array([[0.45, 0.75]]))
    assert not mask[50:70].any()
    assert mask[:50].all() and mask[70:].all()                    # the notes either side stay scored


def test_a_dip_inside_a_word_stays_scored():
    line = dip_line(20)
    far = np.array([[5.0, 5.5]])                                  # a word gap, but not where the dip is
    assert scored_mask(line, word_gaps=far)[50:70].all()


def test_a_dip_is_unscored_when_its_middle_is_in_the_gap_though_the_aligner_is_off_by_a_few_frames():
    line = dip_line(20)                                           # dip 0.50 to 0.70, middle 0.60
    assert not scored_mask(line, word_gaps=np.array([[0.58, 0.80]]))[50:70].any()    # gap starts after the dip starts
    assert scored_mask(line, word_gaps=np.array([[0.62, 0.90]]))[50:70].all()        # the dip is mostly the word's


def test_sung_frames_are_never_unscored_by_a_word_gap():
    line = reference_line([(0.0, 1.0)])                           # reliable all the way: a held vowel across the gap
    assert scored_mask(line, word_gaps=np.array([[0.2, 0.8]])).all()


def test_no_word_gaps_is_todays_mask_exactly():
    rng = np.random.default_rng(3)
    line = reference_line([(0.0, 6.0)])
    conf = np.where(rng.random(len(line.t)) < 0.3, 0.05, 0.9).astype(np.float32)
    line = type(line)(line.t, line.hz, conf)
    today = scored_mask(line)
    assert (scored_mask(line, word_gaps=None) == today).all()
    assert (scored_mask(line, word_gaps=np.zeros((0, 2))) == today).all()


def test_the_unscored_stretch_is_reported_drawn_and_kept_in_notes_mode():
    melody = Melody(dip_line(20), "s", word_gaps=np.array([[0.45, 0.75]]))
    (a, b), = melody.unscored_spans()
    assert a == pytest.approx(0.495, abs=0.011) and b == pytest.approx(0.695, abs=0.011)
    assert melody.target(0.6, 0.0).midi is None
    assert melody.sample(np.array([0.6]))[1][0]
    notes = melody.notes(0.1)
    assert notes.unscored_spans() == melody.unscored_spans()
    assert notes.notes(0.2).unscored_spans() == melody.unscored_spans()
    assert Melody(dip_line(20), "s").unscored_spans() == []       # today, the dip is filled


# --- Lyrics: the word gaps ----------------------------------------------------------------------------------------------
def lyrics_of(lines, verdict="ok"):
    return Lyrics(lines=lines, source="file", source_ref={}, aligner="fake", created_at="2026-12-15", verdict=verdict)


def line_of(words, **kw):
    timed = [w for w in words if w.start_s is not None]
    return LyricLine(text=" ".join(w.text for w in words), words=words, start_s=timed[0].start_s if timed else None,
                     end_s=timed[-1].end_s if timed else None, skipped=kw.get("skipped", False), confidence=-1.0,
                     doubtful=kw.get("doubtful", False))


def test_a_word_gap_runs_from_a_words_end_to_the_next_words_start_across_lines_too():
    lyr = lyrics_of([line_of([LyricWord("a", 1.0, 1.2), LyricWord("b", 1.6, 1.9)]),
                     line_of([LyricWord("c", 3.0, 3.4)])])
    assert word_gaps(lyr).tolist() == [[1.2, 1.6], [1.9, 3.0]]


def test_a_gap_shorter_than_a_tenth_of_a_second_is_no_gap():
    lyr = lyrics_of([line_of([LyricWord("a", 1.0, 1.2), LyricWord("b", 1.25, 1.5)])])
    assert word_gaps(lyr).shape == (0, 2)


def test_no_gap_is_made_across_a_skipped_or_doubtful_line_or_a_word_without_times():
    a, c = line_of([LyricWord("a", 1.0, 1.2)]), line_of([LyricWord("c", 9.0, 9.4)])
    for middle in (line_of([LyricWord("x", None, None)], skipped=True), line_of([LyricWord("x", 4.0, 4.3)], doubtful=True)):
        assert word_gaps(lyrics_of([a, middle, c])).shape == (0, 2)
    inside = line_of([LyricWord("a", 1.0, 1.2), LyricWord("1", None, None), LyricWord("b", 3.0, 3.2)])
    assert word_gaps(lyrics_of([inside])).shape == (0, 2)


def test_a_lyrics_that_does_not_match_the_song_and_a_song_without_lyrics_give_no_gaps(tmp_path):
    words = [LyricWord("a", 1.0, 1.2), LyricWord("b", 2.0, 2.2)]
    assert word_gaps(lyrics_of([line_of(words)], verdict="mismatch")).shape == (0, 2)
    assert word_gaps(None).shape == (0, 2)
    song = library_song(tmp_path, dip_line(20))
    assert word_gaps_of_song(song.dir).shape == (0, 2)
    store.save(song.dir, lyrics_of([line_of(words)]))
    assert word_gaps_of_song(song.dir).tolist() == [[1.2, 2.0]]


# --- the window and the Take store ---------------------------------------------------------------------------------------
def song_with_a_dip(home):
    """A sung song (qa_helpers) whose line has a 0.2 s dip between two 0.5 s notes (frames 50 to 70 of the line, from
    LEAD_S on), with the words "one" and "two" either side of it."""
    song = singing_song(home, notes=[(-500, 1.2)], tail_s=1.0)
    line = dip_line(20)
    save_reference(song.dir / REFERENCE, ReferenceLine((line.t + LEAD_S).astype(np.float32), line.hz, line.confidence))
    store.save(song.dir, lyrics_of([line_of([LyricWord("one", LEAD_S, LEAD_S + 0.5), LyricWord("two", LEAD_S + 0.7, LEAD_S + 1.2)])]))
    return song


def sing_one_take(home, song):
    with QA(home, mic="echo", time_scale=APP_SPEED) as qa:
        qa.set("reference_box", "Melody")
        qa.set("song_box", song.meta.title)
        qa.set("guide_box", True)
        qa.start_take()
        qa.wait_until(lambda: (qa.song_position() or 0) > 1.0, timeout_s=20)
        qa.stop_take()
        return qa.takes()[-1]


def saved_with(home, version: str) -> None:
    """Rewrite every row of takes.csv as if it had been saved with this scoring version ("" = before the column)."""
    path = summary_path(home)
    rows = list(csv.DictReader(open(path)))
    for r in rows:
        r["scoring_version"] = version
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_a_take_saved_with_version_2_replays_and_rescores_with_its_word_gap_stretch(tmp_path):
    song = song_with_a_dip(tmp_path)                              # its vocal sings through the dip: version 3 fills it
    row = sing_one_take(tmp_path, song)
    assert row["scoring_version"] == "3"
    assert saved_reference(tmp_path, row["id"]).scored[52:68].all()
    saved_with(tmp_path, "2")
    assert not saved_reference(tmp_path, row["id"]).scored[52:68].any()
    assert rescore_take(tmp_path, row["id"]).summary is not None


def test_a_take_saved_before_the_scoring_version_keeps_its_stretches_and_its_score(tmp_path):
    song = song_with_a_dip(tmp_path)
    row = sing_one_take(tmp_path, song)
    saved_with(tmp_path, "")                                      # a row from before the column
    assert saved_reference(tmp_path, row["id"]).scored[52:68].all()        # scored as it was: the dip filled
    assert rescore_take(tmp_path, row["id"]).summary is not None          # and it still re-scores


def test_a_song_without_lyrics_scores_as_before(tmp_path):
    song = library_song(tmp_path, dip_line(20), seconds=3.0)
    assert Melody.from_song(song).scored[50:70].all()
