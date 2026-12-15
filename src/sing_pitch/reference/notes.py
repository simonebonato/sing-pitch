"""Notes mode: the reference melody as flat notes on exact semitones.

segment_notes is a pure function of (frame times, reference MIDI, scored mask, Minimum note length). The scored frames
are split into reference Phrases (scored runs separated by a pause of PHRASE_GAP_S or more); inside a Phrase each scored
frame is rounded to its semitone, runs of the same semitone are the first notes, and then the shortest note under the
Minimum note length is merged into a neighbour (the one nearer in pitch; ties: the longer, then the earlier) until none
is left that short, or the Phrase is one note; two neighbours left on the same semitone become one note. A note's semitone is the one held longest over its frames (time-weighted
mode, ties to the one sung first), never the mean: a slide E-F-F#-G held on G is a G. Notes never cross a Phrase, and an
Unscored stretch inside a note stays unscored (only scored frames take the note's semitone). PER_PHRASE (the far end of
the slider) gives one note per Phrase.

Note starts (#93): song times, a sorted array, where the singer starts a new word or syllable (the Lyrics', see
lyrics/note_starts.py). A cut is allowed at each of them, so syllables repeated on one pitch become separate notes; a
segment between two cuts that is shorter than the Minimum note length is a blip and merges as any other (so a start a
few ms off the pitch change leaves the bar where the pitch changed). Without note starts the notes are those of a pitch
line alone, exactly as before.

suggest_min_note_s (#96) is the suggested Minimum note length of a line: the longest length on a 0.05 s grid, from 0.1 s
up to SUGGEST_MAX_S, at which the bars still follow the reference line within SUGGEST_MAX_CENTS (mean absolute distance
between a bar and the unrounded line over the scored frames). A pure function of the line and its note starts."""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

PER_PHRASE = math.inf      # Minimum note length at the far end of the slider: one note per reference Phrase
PHRASE_GAP_S = 0.5         # a pause this long in the reference ends a reference Phrase (as config.phrase_gap_s)
MIN_NOTE_RANGE = (0.1, 4.0)  # the Minimum note length slider's lengths (its far end, one past, is one note per Phrase)
NOTE_LENGTH_STEP_S = 0.05  # ...in steps of this: the one definition of the slider's step
SUGGEST_GRID_S = NOTE_LENGTH_STEP_S      # the suggestion is a multiple of this (the slider's step)
SUGGEST_MIN_S = 0.1        # the shortest suggestion: the slider's low end
SUGGEST_MAX_S = 0.3        # the labelled songs sit at 0.1-0.2 s; 0.3 s was the old default, longer bars flatten the song (#90)
SUGGEST_MAX_CENTS = 64.0   # mean |bar - line| in cents. Zombie (label 0.1 s) and Music To My Eyes (0.2 s) are both within 0.1 s
#                            of their label for any value from 52 to 69.8; 64 is the middle of the plateau where each stays put
SUGGEST_SETTINGS = (SUGGEST_MIN_S, SUGGEST_MAX_S, SUGGEST_GRID_S, SUGGEST_MAX_CENTS)    # a saved suggestion goes stale if these change
_EPS = 1e-9


@dataclass(frozen=True)
class Note:
    start: int      # first frame of the note
    end: int        # last frame + 1 (frames in between that are unscored stay unscored)
    midi: int       # the semitone


def _phrases(t: np.ndarray, ok: np.ndarray, gap_s: float) -> list[np.ndarray]:
    """The frame indices of each reference Phrase: scored frames, split where the time from one scored frame to the next
    is gap_s or more (as PhraseTracker splits the voice)."""
    idx = np.flatnonzero(ok)
    if not len(idx):
        return []
    dt = np.diff(t[idx])
    cuts = np.flatnonzero(dt >= gap_s - _EPS) + 1
    return np.split(idx, cuts)


def _mode(hist: dict[int, int]) -> int:
    """The semitone with the most frames; ties to the one that came first (dicts keep first-seen order)."""
    return max(hist.items(), key=lambda kv: kv[1])[0]


def _merge(a: dict[int, int], b: dict[int, int]) -> dict[int, int]:
    out = dict(a)
    for k, v in b.items():
        out[k] = out.get(k, 0) + v
    return out


def _phrase_notes(semis: np.ndarray, min_frames: float, cuts=()) -> list[tuple[int, int, int]]:
    """(first, last + 1, semitone) in positions of one Phrase's frame list. cuts: the positions (inside the Phrase,
    never 0) where a note start allows a cut even on the same semitone. Segments sit in a linked list and the shortest
    is found with a heap (stale entries skipped), so a long Phrase of many short runs costs n log n."""
    edges = np.union1d(np.flatnonzero(np.diff(semis)) + 1, np.asarray(cuts, dtype=np.int64))
    starts = np.concatenate([[0], edges]).tolist()
    ends = np.concatenate([edges, [len(semis)]]).tolist()
    n = len(starts)
    hist: list[dict[int, int]] = [{int(semis[a]): b - a} for a, b in zip(starts, ends)]
    if math.isinf(min_frames):
        total: dict[int, int] = {}
        for h in hist:
            total = _merge(total, h)
        return [(0, len(semis), _mode(total))]
    mode = [_mode(h) for h in hist]
    cut_at = set(int(c) for c in cuts)
    held = [a in cut_at for a in starts]            # the segment begins at a note start: it stays apart from an equal
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))
    stamp = [0] * n
    alive = n
    heap = [(ends[i] - starts[i], starts[i], i, 0) for i in range(n)]
    heapq.heapify(heap)

    def join(lo: int, hi: int) -> None:           # hi (the next segment after lo) is absorbed into lo
        nonlocal alive
        ends[lo] = ends[hi]
        hist[lo] = _merge(hist[lo], hist[hi])
        mode[lo] = _mode(hist[lo])
        stamp[hi] = -1
        stamp[lo] += 1
        nxt[lo] = nxt[hi]
        if nxt[hi] < n:
            prev[nxt[hi]] = lo
        alive -= 1

    while alive > 1 and heap:
        length, _, i, version = heap[0]
        if stamp[i] != version:
            heapq.heappop(heap)
            continue
        if length >= min_frames - _EPS:
            break
        heapq.heappop(heap)
        left, right = prev[i], nxt[i]
        options = [j for j in (left, right) if 0 <= j < n]
        j = min(options, key=lambda j: (abs(mode[j] - mode[i]), -(ends[j] - starts[j]), j))   # left first on a tie
        lo, hi = min(i, j), max(i, j)
        join(lo, hi)
        if nxt[lo] < n and mode[lo] == mode[nxt[lo]] and not held[nxt[lo]]:   # a blip merged away: the held note on
            join(lo, nxt[lo])                           # either side of it is one note again (unless a note start
        if prev[lo] >= 0 and mode[prev[lo]] == mode[lo] and not held[lo]:   # sits between them)
            lo = prev[lo]
            join(lo, nxt[lo])
        heapq.heappush(heap, (ends[lo] - starts[lo], starts[lo], lo, stamp[lo]))
    out, k = [], 0
    while k < n:
        out.append((starts[k], ends[k], mode[k]))
        k = nxt[k]
    return out


def segment_notes(t, midi, scored, min_note_s: float, phrase_gap_s: float = PHRASE_GAP_S, note_starts=()) -> list[Note]:
    """The notes of a reference line. t: frame times (s); midi: reference MIDI per frame; scored: the scored mask (the
    rest are Unscored stretches); min_note_s: the Minimum note length, PER_PHRASE for one note per Phrase; note_starts:
    song times (s) where a new word or syllable starts, which may cut a note where the pitch does not change."""
    t = np.asarray(t, dtype=np.float64)
    midi = np.asarray(midi, dtype=np.float64)
    ok = np.asarray(scored, dtype=bool) & np.isfinite(midi)
    hop = float(np.median(np.diff(t))) if len(t) > 1 else 0.01
    min_frames = round(min_note_s / hop) if math.isfinite(min_note_s) else math.inf     # whole frames, as scored_mask
    starts = np.asarray(note_starts, dtype=np.float64).ravel()
    starts = starts[np.isfinite(starts)]
    frame_of_start = np.searchsorted(t, starts - hop / 2) if len(starts) else np.zeros(0, dtype=np.int64)
    notes = []
    for idx in _phrases(t, ok, phrase_gap_s):
        semis = np.round(midi[idx]).astype(np.int64)
        cuts = np.searchsorted(idx, frame_of_start[(frame_of_start > idx[0]) & (frame_of_start <= idx[-1])])
        for a, b, semi in _phrase_notes(semis, min_frames, cuts):
            notes.append(Note(int(idx[a]), int(idx[b - 1]) + 1, semi))
    return notes


def note_line(n_frames: int, scored, notes: list[Note]) -> tuple[np.ndarray, np.ndarray]:
    """(MIDI, note index) per frame: the note's semitone on its scored frames, NaN and -1 elsewhere."""
    midi = np.full(n_frames, np.nan)
    index = np.full(n_frames, -1, dtype=np.int64)
    scored = np.asarray(scored, dtype=bool)
    for k, n in enumerate(notes):
        on = scored[n.start:n.end]
        midi[n.start:n.end][on] = n.midi
        index[n.start:n.end][on] = k
    return midi, index


def format_length(min_note_s: float) -> str:
    """How a Minimum note length is written: '0.3 s', '0.15 s' (two decimals only where it needs them), or 'per Phrase'."""
    if math.isinf(min_note_s):
        return "per Phrase"
    text = f"{round(min_note_s, 2):.2f}".rstrip("0")
    return text + ("0 s" if text.endswith(".") else " s")


def mean_bar_error_cents(midi, scored, notes: list[Note]) -> float:
    """Mean absolute distance in cents between the notes' bars and the unrounded reference line, over the scored frames
    (NaN when there are none)."""
    midi = np.asarray(midi, dtype=np.float64)
    scored = np.asarray(scored, dtype=bool) & np.isfinite(midi)
    if not scored.any():
        return math.nan
    bars, _ = note_line(len(midi), scored, notes)
    return float(np.abs(bars[scored] - midi[scored]).mean() * 100.0)


def suggest_min_note_s(t, midi, scored, note_starts=(), max_cents: float = SUGGEST_MAX_CENTS,
                       phrase_gap_s: float = PHRASE_GAP_S) -> float | None:
    """The suggested Minimum note length of a reference line: the longest length, a multiple of SUGGEST_GRID_S from
    SUGGEST_MIN_S to SUGGEST_MAX_S, at which segment_notes' bars are still within max_cents of the line on average. The
    first length that is not is the end of the search (a longer one that happens to fit again is not taken), so a
    suggestion never rests on a lucky length. SUGGEST_MIN_S when even that misses; None when nothing is scored."""
    midi = np.asarray(midi, dtype=np.float64)
    if not (np.asarray(scored, dtype=bool) & np.isfinite(midi)).any():
        return None
    best = SUGGEST_MIN_S
    for k in range(round((SUGGEST_MAX_S - SUGGEST_MIN_S) / SUGGEST_GRID_S) + 1):
        length = round(SUGGEST_MIN_S + k * SUGGEST_GRID_S, 2)
        notes = segment_notes(t, midi, scored, length, phrase_gap_s, note_starts)
        if mean_bar_error_cents(midi, scored, notes) > max_cents:
            break
        best = length
    return best
