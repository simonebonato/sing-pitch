"""From lyrics text and a vocal's letter log-probabilities to timed Lyrics: align (align.py), time each word, and check
each line (is it trusted?) and the whole (does the text belong to this version of the song?)."""
from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .align import HOP_S, align
from .store import LyricLine, Lyrics, LyricWord
from .syllables import lyrics_are_italian, syllable_starts
from .text import letters, words_of


@dataclass(frozen=True)
class CheckConfig:
    """Thresholds of the check, set on 9 imported songs with Whisper as an independent judge (docs/lyrics.md)."""
    skip_cost: float = 8.0            # log-probability per letter of a skipped line (align.py). At 6 the three lines
                                      # Wind of Change's video does not sing were skipped, but so were two sung lines
                                      # of other songs; at 7-9 none was. Squeezed lines are caught below instead.
    doubt_confidence: float = -5.5    # a placed line whose letters average below this is doubtful...
    min_s_per_letter: float = 0.05    # ...or one sung faster than this per letter: squeezed in, not sung there.
                                      # Together: 48 % of the lines Whisper did not hear, 1 % of those it did.
    check_share: float = 0.15         # skipped + doubtful lines beyond this share: "check"
    mismatch_share: float = 0.5       # ... beyond this: "mismatch", the text is not this version's
    sure_confidence: float = -2.0     # a line whose letters average above this was heard clearly
    min_sure_share: float = 0.12      # fewer such lines than this: "mismatch", the text is another song's. With the
                                      # right lyrics 22-100 % of the lines were, with another song's 0-4 %.


def build(lines_text: list[str], logp: np.ndarray, vocab: dict[str, int], *, source: str, source_ref: dict,
          aligner: str, config: CheckConfig = CheckConfig(), blank: int = 0) -> Lyrics:
    # letter ids per line, and which word each letter belongs to
    line_tokens, owners, line_words, line_syllables = [], [], [], []
    silent_e = not lyrics_are_italian([letters(w) for t in lines_text for w in words_of(t)])
    for text in lines_text:
        words = words_of(text)
        toks, own, cuts = [], [], []
        for wi, w in enumerate(words):
            first_tok, kept = len(toks), []                  # the word's letters the aligner hears, and which they are
            for ci, ch in enumerate(letters(w)):
                if ch in vocab:
                    toks.append(vocab[ch])
                    own.append(wi)
                    kept.append(ci)
            # the aligner places letters, so a syllable starts where its first letter was placed
            cuts.append([first_tok + bisect_left(kept, c) for c in syllable_starts(letters(w), silent_e)
                         if bisect_left(kept, c) < len(kept)])
        line_syllables.append(cuts)
        line_tokens.append(np.array(toks, int))
        owners.append(own)
        line_words.append(words)
    a = align(logp, line_tokens, skip_cost=config.skip_cost, blank=blank)

    lines, k = [], 0
    for text, words, toks, own, skipped, cuts in zip(lines_text, line_words, line_tokens, owners, a.skipped,
                                                      line_syllables):
        first, last = a.first[k:k + len(toks)], a.last[k:k + len(toks)]
        k += len(toks)
        if skipped or not len(toks):
            lines.append(LyricLine(text, [LyricWord(w, None, None) for w in words], None, None, True, None, False))
            continue
        starts, ends = {}, {}
        for f, l, wi in zip(first, last, own):
            starts.setdefault(wi, f * HOP_S)
            ends[wi] = (l + 1) * HOP_S
        timed = [LyricWord(w, _r(starts.get(i)), _r(ends.get(i)), _syllables(first, cuts[i])) for i, w in enumerate(words)]
        start, end = first.min() * HOP_S, (last.max() + 1) * HOP_S
        conf = float(np.mean(logp[first, toks]))
        doubtful = conf < config.doubt_confidence or (end - start) / len(toks) < config.min_s_per_letter
        lines.append(LyricLine(text, timed, _r(start), _r(end), False, round(conf, 3), bool(doubtful)))

    with_letters = [ln for ln, toks in zip(lines, line_tokens) if len(toks)]
    bad = sum(ln.skipped or ln.doubtful for ln in with_letters) / max(1, len(with_letters))
    sure = sum(ln.confidence is not None and ln.confidence > config.sure_confidence
               for ln in with_letters) / max(1, len(with_letters))
    if bad > config.mismatch_share or sure < config.min_sure_share:
        verdict = "mismatch"
    else:
        verdict = "check" if bad > config.check_share else "ok"
    return Lyrics(lines, source, source_ref, aligner, datetime.now().isoformat(timespec="seconds"), verdict)


def _syllables(first: np.ndarray, tokens: list[int]) -> tuple[float, ...]:
    """The times (s) the letters at these positions in the line start at; strictly rising, as one syllable starts after
    the one before."""
    out: list[float] = []
    for k in tokens:
        t = round(float(first[k]) * HOP_S, 3)
        if not out or t > out[-1]:
            out.append(t)
    return tuple(out)


def _r(x):
    return None if x is None else round(float(x), 3)
