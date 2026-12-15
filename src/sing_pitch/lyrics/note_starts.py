"""The NOTE STARTS of a song's Lyrics: the song times where the singer starts a new word or syllable. This is the input
Melody's Notes segmentation takes (reference/melody.py, Melody.notes(note_starts=)): a sorted, duplicate-free float64
array of song times in original-tempo seconds, empty when there are none."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .store import Lyrics, load


def note_starts(lyrics: Lyrics | None) -> np.ndarray:
    """Sorted song times (s) of the syllable starts of every timed word, or of its start where the file has no syllables
    (a Lyrics file of the first format, a line the editor re-spread). Skipped and doubtful lines give none (their
    times are not trusted), nor does a Lyrics whose verdict is "mismatch" (the text is another song's)."""
    if lyrics is None or lyrics.verdict == "mismatch":
        return np.zeros(0)
    times = []
    for line in lyrics.lines:
        if line.skipped or line.doubtful:
            continue
        for word in line.words:
            if word.start_s is None:
                continue
            times.extend(word.syllable_starts_s or (word.start_s,))
    return np.unique(np.asarray(times, dtype=np.float64))


def note_starts_of_song(song_dir: Path) -> np.ndarray:
    """The note starts of the song in this folder; empty when it has no Lyrics, or a file that cannot be read."""
    try:
        return note_starts(load(song_dir))
    except Exception:
        return np.zeros(0)
