"""A suggested Minimum note length per song (#96): the longest length whose Notes bars still follow the reference line
within a set number of cents, computed once from the song's Melody and its note starts, stored beside the value the
singer set. A singer-set value is never overwritten; a song with neither opens at 0.15 s. Synthetic lines only (the
songs' audio is not in the repo); the labelled real songs are checked in test_note_length_labels.py."""
import json

import numpy as np
from melody_helpers import library_song, reference_line
from qa_helpers import singing_song

from sing_pitch.library import Library, PlayerSettings
from sing_pitch.library.player_settings import DEFAULT_MIN_NOTE_S
from sing_pitch.qa import QA
from sing_pitch.reference import Melody
from sing_pitch.reference.notes import SUGGEST_MAX_S, SUGGEST_MIN_S

STEPS = [(-500 + 100 * (k % 4), 0.5) for k in range(8)]          # eight half-second notes, a semitone apart on the up
QUICK = [(-500 + 300 * (k % 2), 0.12) for k in range(20)]       # 120 ms notes jumping three semitones: every one counts


# --- Melody: a pure function of the line and its note starts -----------------------------------------------------------
def test_notes_longer_than_the_minimum_leave_room_for_a_long_suggestion_up_to_the_cap():
    mel = Melody(reference_line(STEPS), "s")
    assert mel.suggested_min_note_s() == SUGGEST_MAX_S        # no length up to the cap changes a bar of 0.5 s


def test_quick_notes_that_all_count_get_the_shortest_suggestion():
    assert Melody(reference_line(QUICK), "s").suggested_min_note_s() == SUGGEST_MIN_S    # 0.15 s would merge them away


def test_a_note_a_little_longer_than_the_blips_sets_the_suggestion_just_below_it():
    line = reference_line([(-500, 0.4), (-200, 0.25), (-500, 0.4), (-200, 0.25)] * 3)
    suggested = Melody(line, "s").suggested_min_note_s()
    assert 0.25 - 0.05 <= suggested <= 0.25              # a 0.3 s minimum would swallow every 0.25 s note


def test_a_short_blip_inside_a_held_note_does_not_hold_the_suggestion_down():
    line = reference_line([(-500, 1.0), (-100, 0.04), (-500, 1.0)] * 4)
    assert Melody(line, "s").suggested_min_note_s() == SUGGEST_MAX_S      # the blips merge away at 0.1 s and cost nothing


def test_the_suggestion_is_the_same_for_the_same_inputs_and_note_starts_in_any_order():
    mel = Melody(reference_line(STEPS), "s")
    starts = np.array([0.0, 0.5, 1.0, 1.5])
    assert mel.suggested_min_note_s(starts) == mel.suggested_min_note_s(starts) == mel.suggested_min_note_s(starts[::-1])
    assert mel.suggested_min_note_s(np.append(starts, starts)) == mel.suggested_min_note_s(starts)


def test_a_note_start_cuts_a_bar_but_costs_no_cents_where_the_pitch_is_the_same():
    held = Melody(reference_line([(-500, 1.0), (-300, 1.0)] * 3), "s")
    every_tenth = np.arange(0.05, 6.0, 0.1)                 # cuts inside every held note: bars of 0.1 s on one pitch
    assert held.suggested_min_note_s(every_tenth) == held.suggested_min_note_s() == SUGGEST_MAX_S
    assert len(held.notes(0.1, every_tenth).note_list) > len(held.notes(0.1).note_list)


def test_a_melody_with_nothing_scored_has_no_suggestion():
    line = reference_line([(-500, 1.0)], confidence=0.0)
    assert Melody(line, "s").suggested_min_note_s() is None


def test_the_suggestion_sits_on_the_slider_grid_and_in_its_range():
    for notes in (STEPS, QUICK):
        s = Melody(reference_line(notes), "s").suggested_min_note_s()
        assert 0.1 <= s <= 4.0 and abs(round(s / 0.05) * 0.05 - s) < 1e-9


# --- the store: the singer's value and the suggestion are two values ------------------------------------------------------
def test_the_default_with_no_suggestion_is_015_s():
    assert DEFAULT_MIN_NOTE_S == 0.15
    s = PlayerSettings()
    assert s.min_note_s is None and s.suggested_min_note_s is None and s.note_length_s == 0.15


def test_the_note_length_a_song_opens_at_is_the_singers_value_else_the_suggestion_else_the_default():
    assert PlayerSettings(min_note_s=0.3, suggested_min_note_s=0.1).note_length_s == 0.3
    assert PlayerSettings(suggested_min_note_s=0.2).note_length_s == 0.2
    assert PlayerSettings().note_length_s == 0.15


def test_both_values_survive_a_reopen_and_a_file_of_the_old_format_keeps_its_value_as_the_singers(tmp_path):
    song = library_song(tmp_path, reference_line(STEPS))
    store = Library(tmp_path).player_settings(song.id)
    store.save(PlayerSettings(suggested_min_note_s=0.2, suggestion_key="k"))
    loaded = Library(tmp_path).player_settings(song.id).load()
    assert (loaded.min_note_s, loaded.suggested_min_note_s, loaded.suggestion_key) == (None, 0.2, "k")
    (song.dir / "player.json").write_text(json.dumps({"notes": True, "min_note_s": 0.1}))     # a file from before
    old = Library(tmp_path).player_settings(song.id).load()
    assert (old.min_note_s, old.suggested_min_note_s) == (0.1, None)


# --- the window: a new song opens at its suggestion, the singer's value is kept -----------------------------------------
def open_song(qa, song, notes=True):
    qa.set("reference_box", "Melody")
    if notes:
        qa.set("notes_box", True)
    qa.set("song_box", song.meta.title)


def test_without_notes_mode_choosing_a_song_reads_no_onsets_and_works_out_no_suggestion(tmp_path, monkeypatch):
    from sing_pitch.reference import onsets

    calls = []
    real = onsets.detect_onsets
    monkeypatch.setattr(onsets, "detect_onsets", lambda samples, sr: calls.append(1) or real(samples, sr))
    song = singing_song(tmp_path, notes=QUICK, title="Quick")
    with QA(tmp_path) as qa:
        open_song(qa, song, notes=False)
        assert calls == [] and qa.suggested_note_length_s() is None
        assert Library(tmp_path).player_settings(song.id).load().suggested_min_note_s is None
        qa.set("notes_box", True)                                      # Notes on: now, once
        assert len(calls) == 1
        assert qa.note_length_s() == qa.suggested_note_length_s() == 0.1
        assert "0.1 s" in qa.text("note_length_label")


def test_a_new_song_opens_at_its_suggestion_and_the_slider_marks_it(tmp_path):
    song = singing_song(tmp_path, notes=QUICK, title="Quick")
    with QA(tmp_path) as qa:
        open_song(qa, song)
        assert qa.note_length_s() == qa.suggested_note_length_s() == 0.1
        assert "0.1 s" in qa.text("note_length_label")
    saved = Library(tmp_path).player_settings(song.id).load()
    assert (saved.min_note_s, saved.suggested_min_note_s) == (None, 0.1)       # the suggestion is stored, as a suggestion


def test_another_song_opens_at_its_own_suggestion(tmp_path):
    slow = singing_song(tmp_path, notes=[(-500 + 100 * (k % 4), 0.9) for k in range(6)], title="Slow")
    with QA(tmp_path) as qa:
        open_song(qa, slow)
        assert qa.note_length_s() == qa.suggested_note_length_s() == SUGGEST_MAX_S


def test_a_value_the_singer_set_stays_and_is_never_replaced_by_the_suggestion(tmp_path):
    song = singing_song(tmp_path, notes=QUICK, title="Quick")
    with QA(tmp_path) as qa:
        open_song(qa, song)
        qa.set("note_length_slider", 8)                                # 0.4 s, set by the singer
        qa.set("guide_box", True)                                      # another control saves the settings again
    with QA(tmp_path) as qa:
        open_song(qa, song)
        assert qa.note_length_s() == 0.4 and qa.suggested_note_length_s() == 0.1     # the mark stays on the suggestion
    saved = Library(tmp_path).player_settings(song.id).load()
    assert (saved.min_note_s, saved.suggested_min_note_s) == (0.4, 0.1)


def test_changing_another_control_does_not_make_the_suggestion_the_singers_value(tmp_path):
    song = singing_song(tmp_path, notes=QUICK, title="Quick")
    with QA(tmp_path) as qa:
        open_song(qa, song)
        qa.set("guide_box", True)
    assert Library(tmp_path).player_settings(song.id).load().min_note_s is None


def test_a_song_with_no_suggestion_opens_at_the_default(tmp_path):
    song = library_song(tmp_path, reference_line([(-500, 1.0)], confidence=0.0), title="Silent")
    with QA(tmp_path) as qa:
        open_song(qa, song)
        assert qa.note_length_s() == 0.15 and qa.suggested_note_length_s() is None
        assert "0.15 s" in qa.text("note_length_label")
