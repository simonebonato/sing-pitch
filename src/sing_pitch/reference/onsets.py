"""Onsets in a song's separated vocal: the song times where the voice makes a new attack (a word, a syllable, a repeated
"do, do, do" on one pitch). They are note starts for Melody's Notes segmentation (Melody.notes(note_starts=)) where the
song has no Lyrics, and inside words the Lyrics do not split (lyrics/note_starts.py, with_voice).

How a new attack shows: the level of the voice (150 Hz to 5 kHz, in dB, a frame every 10 ms) climbs at least RISE_DB from
the lowest level of the 60 ms before it. A held note, vibrato and a fading tail do not climb; a consonant, a breath that
becomes a word, or a note sung again after a dip does. The detector is pure numpy (no librosa, no model).

Cost: about 0.2 s per minute of song on a laptop (measured, docs/qa.md notes), so it is computed once per song the first
time its Notes bars are drawn and kept in the song's folder (onsets.npz). It runs when a song is chosen in Notes mode, or
when a Take is replayed or re-scored, never while a Take is running."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from ..library.library import VOCALS

ONSETS = "onsets.npz"
VERSION = 1                 # bump when the detector changes: a cache of another version is computed again

HOP_S = 0.010               # a level every 10 ms, the reference line's frame
WINDOW_S = 0.032
BAND_HZ = (150.0, 5000.0)   # where a sung attack lives; the rumble below and the hiss above are left out
RISE_DB = 5.0               # a new attack: the level climbs this much above the lowest of the frames before it
LOOK_BACK = 6               # frames (60 ms)
MIN_GAP_S = 0.08            # two onsets closer than this are one attack (the stronger stays)
GATE_DB = 45.0              # an onset must be louder than this below the song's loud passages (95th percentile)
LATE_FRAMES = 2             # the level peaks about 20 ms after the aligner's letter starts: reported this much earlier
_CHUNK = 2048               # frames per block, so that a 5-minute song is never one 200 MB array


def _levels(x: np.ndarray, sr: int) -> np.ndarray:
    """dB level per frame of x in BAND_HZ: a frame every HOP_S, WINDOW_S long. float32 in, float64 out."""
    hop, n = round(sr * HOP_S), round(sr * WINDOW_S)
    if len(x) < n:
        return np.zeros(0)
    window = np.hanning(n).astype(np.float32)
    freq = np.fft.rfftfreq(n, 1.0 / sr)
    band = (freq >= BAND_HZ[0]) & (freq <= min(BAND_HZ[1], sr / 2))
    frames = sliding_window_view(x, n)[::hop]
    out = np.empty(len(frames))
    for a in range(0, len(frames), _CHUNK):
        power = np.abs(np.fft.rfft(frames[a:a + _CHUNK] * window, axis=1)) ** 2
        out[a:a + _CHUNK] = 10.0 * np.log10(power[:, band].sum(axis=1) + 1e-10)
    return out


def detect_onsets(samples, sr: int) -> np.ndarray:
    """Sorted song times (s) of the new attacks in a vocal: float64, empty for silence. samples: mono, or stereo
    (frames, 2) which is read as its mean."""
    x = np.asarray(samples, dtype=np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    level = _levels(x, sr)
    if len(level) < LOOK_BACK + 3:
        return np.zeros(0)
    level = np.convolve(level, np.ones(3) / 3, "same")
    before = np.full(len(level), np.inf)                         # the lowest level of the LOOK_BACK frames before each
    before[LOOK_BACK:] = sliding_window_view(level, LOOK_BACK)[:-1].min(axis=1)
    before[:LOOK_BACK] = level[:LOOK_BACK]
    rise = level - before
    gate = np.percentile(level, 95) - GATE_DB
    peak = np.zeros(len(level), dtype=bool)
    peak[1:-1] = (rise[1:-1] >= RISE_DB) & (rise[1:-1] >= rise[:-2]) & (rise[1:-1] > rise[2:]) & (level[1:-1] > gate)
    min_gap, kept = round(MIN_GAP_S / HOP_S), []
    for i in np.flatnonzero(peak):
        if kept and i - kept[-1] < min_gap:
            if rise[i] > rise[kept[-1]]:
                kept[-1] = i
        else:
            kept.append(int(i))
    return np.maximum(np.asarray(kept, dtype=np.float64) - LATE_FRAMES, 0.0) * HOP_S


def onsets_of_song(song_dir: Path) -> np.ndarray:
    """The onsets of the song in this folder, from its cache (onsets.npz) or, the first time, from its vocal, which is
    then cached. The cache holds the version of the detector and the vocal's size and modification time, so another
    vocal in the folder (a re-import) or another detector computes them again. Empty when the vocal cannot be read."""
    song_dir = Path(song_dir)
    vocal = song_dir / VOCALS
    try:
        stat = vocal.stat()
        key = np.array([VERSION, stat.st_size, stat.st_mtime_ns], dtype=np.int64)
    except OSError:
        return np.zeros(0)
    try:
        with np.load(song_dir / ONSETS) as f:
            if np.array_equal(f["key"], key):
                return np.asarray(f["times"], dtype=np.float64)
    except Exception:                                            # absent, cut off, not an npz: computed again
        pass
    try:
        import soundfile as sf

        samples, sr = sf.read(str(vocal), dtype="float32", always_2d=True)
        times = detect_onsets(samples, sr)
    except Exception:
        return np.zeros(0)
    tmp = song_dir / (ONSETS + ".tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, key=key, times=times)
        os.replace(tmp, song_dir / ONSETS)
    except OSError:                                              # a folder that cannot be written still gets its bars
        tmp.unlink(missing_ok=True)
    return times
