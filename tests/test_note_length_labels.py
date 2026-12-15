"""The suggested Minimum note length against the lengths the singer set by ear (#96). The songs' audio and Lyrics are
copyrighted and not in the repo, so this runs only when SING_PITCH_LABEL_HOME points at a scratch home holding copies
of them (songs/<folder>), e.g. the QA home of the #96 handoff; otherwise it is skipped."""
import os
from pathlib import Path

import pytest

from sing_pitch.library import Library
from sing_pitch.lyrics.note_starts import song_note_starts
from sing_pitch.reference import Melody

LABELS = {"zombie": 0.1, "music to my eyes": 0.2}          # set by ear by the singer, 2026-12
HOME = os.environ.get("SING_PITCH_LABEL_HOME")


@pytest.mark.skipif(not HOME or not Path(HOME).is_dir(), reason="SING_PITCH_LABEL_HOME: no copies of the labelled songs")
def test_the_suggestion_is_within_a_tenth_of_a_second_of_each_label():
    songs = {s.meta.title.lower(): s for s in Library(Path(HOME)).list_songs()}
    found = 0
    for name, label in LABELS.items():
        song = next((s for title, s in songs.items() if name in title), None)
        if song is None:
            continue
        found += 1
        starts, _ = song_note_starts(song.dir)
        suggested = Melody.from_song(song).suggested_min_note_s(starts)
        assert abs(suggested - label) <= 0.1 + 1e-9, f"{song.meta.title}: suggested {suggested} s, label {label} s"
    assert found, "none of the labelled songs is in SING_PITCH_LABEL_HOME"
