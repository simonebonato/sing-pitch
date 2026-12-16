"""A number track computed once from a song's separated vocal and kept in the song's folder (onsets.npz, level.npz).
The file holds the computing version and the vocal's size and modification time, so another vocal in the folder (a
re-import) or another version computes it again. Reading the vocal takes 0.3-0.5 s on a 5-minute song: never while a
Take is running."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable

import numpy as np

from ..library.library import VOCALS


def cached_from_vocal(song_dir: Path, name: str, version: int,
                      compute: Callable[[np.ndarray, int], np.ndarray]) -> np.ndarray:
    """compute(samples, sample rate) of the vocal in this song folder, from the cache file `name` or, the first time, from
    the vocal, then cached. float64; empty when the vocal cannot be read. A folder that cannot be written still gets it."""
    song_dir = Path(song_dir)
    vocal = song_dir / VOCALS
    try:
        stat = vocal.stat()
        key = np.array([version, stat.st_size, stat.st_mtime_ns], dtype=np.int64)
    except OSError:
        return np.zeros(0)
    try:
        with np.load(song_dir / name) as f:
            if np.array_equal(f["key"], key):
                return np.asarray(f["values"], dtype=np.float64)
    except Exception:                                            # absent, cut off, not an npz: computed again
        pass
    try:
        import soundfile as sf

        samples, sr = sf.read(str(vocal), dtype="float32", always_2d=True)
        values = np.asarray(compute(samples, sr), dtype=np.float64)
    except Exception:
        return np.zeros(0)
    tmp = song_dir / (name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, key=key, values=values)
        os.replace(tmp, song_dir / name)
    except OSError:
        tmp.unlink(missing_ok=True)
    return values
