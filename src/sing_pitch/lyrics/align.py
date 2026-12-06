"""Place the Lyrics' letters on the timeline of a song's vocal: CTC forced alignment (Viterbi) in which whole lines may
be skipped.

Input: log-probabilities of each letter and of CTC's blank every HOP_S of the vocal (aligner.py), and the Lyrics as
lines of letter ids. Output: the first and last frame of every letter, and which lines were skipped.

Why lines can be skipped: lyrics found online often belong to another version of the song than the one imported (a
video with one chorus less, a live take). Plain forced alignment must place every letter somewhere, so it squeezes the
lines that are not sung into a moment between others. Here a run of lines may be left out, at `skip_cost` per letter,
where squeezing it in would cost more. On the imported songs the lines after a missing chorus were placed right either
way (Wind of Change's video: 18 s earlier than LRCLIB's version, which Whisper confirmed); skipping only spares the
squeezed lines, and build.py's check catches those too. Measured: docs/lyrics.md."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

HOP_S = 0.02                 # MMS (wav2vec2): one frame per 20 ms
NEG = -1e30


@dataclass(frozen=True)
class Alignment:
    first: np.ndarray        # per letter (all lines, in order): first frame it is sung at; -1 in a skipped line
    last: np.ndarray         # per letter: last frame it is held; -1 in a skipped line
    skipped: list[bool]      # per line
    score: float             # log-probability of the path, skip costs included


def align(logp: np.ndarray, lines: list[np.ndarray], skip_cost: float | None = 8.0, blank: int = 0) -> Alignment:
    """logp: (T, V) log-probabilities. lines: letter ids per line; a line without letters counts as skipped.
    skip_cost: log-probability charged per letter of a skipped line; None: every line must be placed."""
    sizes = [len(x) for x in lines]
    n_tok = sum(sizes)
    if n_tok == 0:
        return Alignment(np.zeros(0, int), np.zeros(0, int), [True] * len(lines), 0.0)
    tokens = np.concatenate([np.asarray(x, int) for x in lines if len(x)])
    T, S = logp.shape[0], 2 * n_tok + 1
    ext = np.full(S, blank)
    ext[1::2] = tokens
    direct = np.zeros(S, bool)                            # token -> next token without a blank, when they differ
    direct[3::2] = ext[3::2] != ext[1:-2:2]

    real = [j for j, n in enumerate(sizes) if n]          # lines with letters
    starts = np.cumsum([0] + [sizes[j] for j in real])    # their first letter's index; starts[-1] = n_tok
    L = len(real)
    first_state = 2 * starts[:-1] + 1                     # each real line's first and last letter state
    last_state = 2 * (starts[1:] - 1) + 1
    before = starts.astype(float)                         # letters in the real lines before line k, k = 0..L
    skipping = skip_cost is not None and L > 1
    if skipping:
        targets = first_state[1:] - 1                     # the blank before real line j, j = 1..L-1
        k_idx = np.arange(L + 1)
        skip_src = np.zeros((T, L), np.int32)             # [t, j]: the state a skip into line j came from

    dp = np.full(S, NEG)
    dp[0], dp[1] = logp[0, blank], logp[0, ext[1]]
    back = np.zeros((T, S), np.int8)                      # 0 stay, 1 from s-1, 2 from s-2, 3 a skip (skip_src)
    cols = np.arange(S)
    for t in range(1, T):
        cand = np.stack([dp, np.concatenate(([NEG], dp[:-1])), np.concatenate(([NEG, NEG], dp[:-2]))])
        cand[2, ~direct] = NEG
        code = cand.argmax(0)
        new = cand[code, cols]
        if skipping:
            # "done with line k-1" (k = 0: nothing sung yet, the start blank), then lines k .. j-1 left out
            tail = np.maximum(dp[last_state], dp[last_state + 1])
            ends = np.concatenate(([dp[0]], tail))
            end_state = np.concatenate(([0], np.where(dp[last_state] >= dp[last_state + 1], last_state,
                                                       last_state + 1)))
            gain = ends + skip_cost * before                # minus skip_cost * before[j] gives the cost of k .. j-1
            best = np.maximum.accumulate(gain)
            arg = np.maximum.accumulate(np.where(gain >= best, k_idx, 0))
            value = best[:L - 1] - skip_cost * before[1:L]  # into line j from the best k <= j - 1
            win = value > new[targets]
            if win.any():
                new[targets[win]] = value[win]
                code[targets[win]] = 3
                skip_src[t, 1:][win] = end_state[arg[:L - 1]][win]
        back[t] = code
        dp = new + logp[t, ext]

    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    total = float(dp[s])
    if skipping:                                          # or end on line i with every line after it left out
        for i in range(L - 1):
            a, b = last_state[i], last_state[i] + 1
            e = max(dp[a], dp[b]) - skip_cost * (before[L] - before[i + 1])
            if e > total:
                total, s = float(e), int(a if dp[a] >= dp[b] else b)
        line_of_target = {int(x): j for j, x in enumerate(targets, start=1)}

    first, last = np.full(n_tok, -1), np.full(n_tok, -1)
    s = int(s)
    for t in range(T - 1, -1, -1):
        if s % 2:
            first[s // 2] = t
            if last[s // 2] < 0:
                last[s // 2] = t
        if t == 0:
            break
        c = int(back[t, s])
        s = int(skip_src[t, line_of_target[s]]) if c == 3 else s - c
    skipped = [True] * len(lines)
    for pos, j in enumerate(real):
        skipped[j] = bool((first[starts[pos]:starts[pos + 1]] < 0).all())
    return Alignment(first, last, skipped, total)
