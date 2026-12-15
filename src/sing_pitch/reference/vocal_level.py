"""The LEVEL of a song's separated vocal: its loudness in dB every 10 ms (the reference line's frame), the 25 ms RMS
around each frame. It tells a pause, where the vocal is quiet, from a consonant or a held vowel the pitch extractor is
unsure of, where it is not. Melody's scored mask takes it as one input (reference/melody.py, scored_mask(vocal_db=)):
a short dip in the reference is filled as an s, t or breath unless the vocal is quiet there (a Quiet dip).

Computed once per song from its vocal and kept in the song's folder (level.npz, vocal_cache.py); the first Melody
of a song reads the vocal (a song is chosen, a Take is replayed or re-scored), never while a Take is running."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .vocal_cache import cached_from_vocal

LEVEL = "level.npz"
VERSION = 1                 # bump when the measure changes: a cache of another version is computed again
HOP_S = 0.010               # frame i is at song time i * HOP_S, the reference line's grid
WINDOW_S = 0.025            # the RMS is taken over this much audio centred on the frame
SILENT_DB = -120.0          # digital silence (the floor, so a log of 0 is never taken)


def vocal_level(samples, sr: int) -> np.ndarray:
    """dB level of a vocal at song times 0, HOP_S, 2 HOP_S, ... to its end. samples: mono, or (frames, channels),
    read as the mean of the channels."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if not len(x):
        return np.zeros(0)
    energy = np.concatenate([[0.0], np.cumsum(x.astype(np.float64) ** 2)])
    centre = np.round(np.arange(0.0, len(x) / sr, HOP_S) * sr).astype(np.int64)
    half = round(WINDOW_S * sr / 2)
    lo, hi = np.clip(centre - half, 0, len(x)), np.clip(centre + half, 0, len(x))
    power = (energy[hi] - energy[lo]) / np.maximum(hi - lo, 1)
    return np.maximum(10.0 * np.log10(np.maximum(power, 1e-30)), SILENT_DB)


def vocal_level_of_song(song_dir: Path) -> np.ndarray:
    """The level of the vocal of the song in this folder (frame i at i * HOP_S), from its cache or, the first time,
    from the vocal. Empty when the vocal cannot be read."""
    return cached_from_vocal(song_dir, LEVEL, VERSION, _measure)


def level_at(levels: np.ndarray, song_t) -> np.ndarray | None:
    """The level at each song time (the nearest frame); None when there is no level (a vocal that cannot be read)."""
    if not len(levels):
        return None
    i = np.clip(np.round(np.asarray(song_t, dtype=np.float64) / HOP_S).astype(np.int64), 0, len(levels) - 1)
    return levels[i]


def _measure(samples: np.ndarray, sr: int) -> np.ndarray:
    return vocal_level(samples, sr)                              # looked up at call time: a test may count the calls
