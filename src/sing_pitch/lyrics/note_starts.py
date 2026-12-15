"""The NOTE STARTS of a song's Lyrics: the song times where the singer starts a new word or syllable. This is the input
Melody's Notes segmentation takes (reference/melody.py, Melody.notes(note_starts=)): a sorted, duplicate-free float64
array of song times in original-tempo seconds, empty when there are none. They come from the Lyrics (note_starts) and,
with the voice (#95, with_voice), from the onsets of the separated vocal (reference/onsets.py)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..reference.onsets import onsets_of_song
from .store import Lyrics, load

SAME_START_S = 0.1          # an onset this close to a Lyrics start is that start, not a second cut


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


def with_voice(lyrics: Lyrics | None, onsets: np.ndarray) -> tuple[np.ndarray, str]:
    """(note starts, where they come from): the Lyrics' starts kept as they are, and the vocal's onsets added where the
    Lyrics do not decide. The source is "lyrics", "voice", "lyrics+voice", or "" for none.

    An onset is dropped when it is within SAME_START_S of a Lyrics start (it is that start), and when it falls inside a
    line the Lyrics trust but between its words or past its last word (the Lyrics say nobody sings there). So inside a
    trusted word an onset adds a cut (a word sung on three attacks), and where the Lyrics do not know (no Lyrics, a
    "mismatch" verdict, a skipped or doubtful line, before the first line, between lines) the voice alone decides."""
    onsets = np.unique(np.asarray(onsets, dtype=np.float64).ravel())
    onsets = onsets[np.isfinite(onsets)]
    from_lyrics = note_starts(lyrics)
    keep = np.ones(len(onsets), dtype=bool)
    if len(from_lyrics) and len(onsets):
        keep &= _nearest_distance(onsets, from_lyrics) > SAME_START_S
        for line in lyrics.lines:
            if line.skipped or line.doubtful or line.start_s is None or line.end_s is None:
                continue
            in_word = np.zeros(len(onsets), dtype=bool)
            for word in line.words:
                if word.start_s is not None and word.end_s is not None:
                    in_word |= (onsets >= word.start_s) & (onsets <= word.end_s)
            keep &= ~((onsets >= line.start_s) & (onsets <= line.end_s)) | in_word
    added = onsets[keep]
    starts = np.unique(np.concatenate([from_lyrics, added]))
    source = "+".join(name for name, on in (("lyrics", len(from_lyrics)), ("voice", len(added))) if on)
    return starts, source


def _nearest_distance(times: np.ndarray, sorted_times: np.ndarray) -> np.ndarray:
    """For each of times, how far (s) the nearest of sorted_times (sorted, not empty) is."""
    right = np.clip(np.searchsorted(sorted_times, times), 0, len(sorted_times) - 1)
    left = np.clip(right - 1, 0, len(sorted_times) - 1)
    return np.minimum(np.abs(times - sorted_times[left]), np.abs(times - sorted_times[right]))


def song_note_starts(song_dir: Path, lyrics: Lyrics | None = None) -> tuple[np.ndarray, str]:
    """The note starts of the song in this folder, and their source (see with_voice): the Lyrics' (the caller's, e.g. the
    open editor's, else lyrics.json) and the onsets of its vocal (computed once and kept, reference/onsets.py). The first
    call on a song reads its vocal: not while a Take is running."""
    try:
        lyrics = lyrics if lyrics is not None else load(song_dir)
    except Exception:
        lyrics = None
    return with_voice(lyrics, onsets_of_song(song_dir))


def note_starts_from(song_dir: Path, source: str) -> np.ndarray:
    """The note starts a Take saved with this source ("lyrics", "voice", "lyrics+voice"; "" = none) has on the song now:
    what its replay and re-score cut the bars at. "lyrics" is the Lyrics alone, as the Takes of #93 were scored."""
    if source == "lyrics":
        return note_starts_of_song(song_dir)
    if source == "voice":
        return with_voice(None, onsets_of_song(song_dir))[0]
    if source == "lyrics+voice":
        return song_note_starts(song_dir)[0]
    return np.zeros(0)
