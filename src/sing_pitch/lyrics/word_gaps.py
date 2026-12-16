"""The WORD GAPS of a song's Lyrics: the song times between one word's end and the next word's start. The aligner ends
a word at its last letter, so most of a Word gap is still sung: it does not say the singer stopped. Scoring version 2
took them as an input of Melody's scored mask (reference/melody.py, scored_mask(word_gaps=)), and its Takes still
replay that way; version 3 cuts Quiet dips from the vocal's level instead. An (n, 2) float64 array of (start, end) in
original-tempo seconds, empty when there are none."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .store import Lyrics, load

MIN_GAP_S = 0.1      # a shorter Word gap is not counted (a consonant or a breath between two words)


def word_gaps(lyrics: Lyrics | None) -> np.ndarray:
    """(start, end) of each gap of at least MIN_GAP_S between two neighbouring words, across the end of a line too. None
    is made across a skipped or doubtful line or a word without times (what is sung there is not known), and a Lyrics
    whose verdict is "mismatch" (the text is another song's) gives none."""
    gaps: list[tuple[float, float]] = []
    if lyrics is not None and lyrics.verdict != "mismatch":
        previous_end = None
        for line in lyrics.lines:
            if line.skipped or line.doubtful:
                previous_end = None
                continue
            for word in line.words:
                if word.start_s is None or word.end_s is None:
                    previous_end = None
                    continue
                if previous_end is not None and word.start_s - previous_end >= MIN_GAP_S:
                    gaps.append((previous_end, word.start_s))
                previous_end = word.end_s
    return np.asarray(gaps, dtype=np.float64).reshape(-1, 2)


def word_gaps_of_song(song_dir: Path) -> np.ndarray:
    """The word gaps of the song in this folder; empty when it has no Lyrics, or a file that cannot be read."""
    try:
        return word_gaps(load(song_dir))
    except Exception:
        return np.zeros((0, 2))
