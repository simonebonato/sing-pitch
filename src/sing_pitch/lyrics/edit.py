"""Hand corrections to timed Lyrics (the editor, ui/lyrics_editor.py): move lines, mark them sung or not, fix a line's
text. Each returns new Lyrics; nothing is written until the editor saves. A line the user touched is no longer
doubtful: a person has checked it."""
from __future__ import annotations

from dataclasses import replace

from .store import LyricLine, Lyrics, LyricWord
from .text import letters, words_of

MIN_LINE_S = 0.6             # a line put back by hand, between two placed lines, gets at least this long


def shift(lyrics: Lyrics, indices, delta_s: float) -> Lyrics:
    """Move the given lines (every word with them) by delta_s seconds; never before the song's start."""
    lines = list(lyrics.lines)
    for i in indices:
        ln = lines[i]
        if ln.skipped or ln.start_s is None:
            continue
        d = max(delta_s, -ln.start_s)
        lines[i] = replace(ln, start_s=_r(ln.start_s + d), end_s=_r(ln.end_s + d), doubtful=False,
                           words=[replace(w, start_s=_add(w.start_s, d), end_s=_add(w.end_s, d)) for w in ln.words])
    return replace(lyrics, lines=lines)


def set_sung(lyrics: Lyrics, indices, sung: bool) -> Lyrics:
    """Mark lines not sung in this version (they keep their text, lose their times), or sung: a line put back gets the
    gap between the placed lines around it, its words spread by their letters (move it after if needed)."""
    lines = list(lyrics.lines)
    for i in sorted(indices):
        ln = lines[i]
        if not sung:
            lines[i] = replace(ln, skipped=True, doubtful=False, start_s=None, end_s=None,
                               words=[LyricWord(w.text, None, None) for w in ln.words])
        elif ln.skipped:
            before = next((lines[k].end_s for k in range(i - 1, -1, -1) if not lines[k].skipped), 0.0)
            after = next((lines[k].start_s for k in range(i + 1, len(lines)) if not lines[k].skipped), None)
            start = before
            end = max(start + MIN_LINE_S, after if after is not None else start + 2.0)
            lines[i] = _timed(ln.text, start, end)
    return replace(lyrics, lines=lines)


def set_text(lyrics: Lyrics, index: int, text: str) -> Lyrics:
    """A line's text corrected: its words spread over the line's own span by their letters (it keeps its place)."""
    text = " ".join(text.split())
    ln = lyrics.lines[index]
    if not text or text == ln.text:
        return lyrics
    lines = list(lyrics.lines)
    if ln.skipped or ln.start_s is None:
        lines[index] = replace(ln, text=text, words=[LyricWord(w, None, None) for w in words_of(text)])
    else:
        lines[index] = _timed(text, ln.start_s, ln.end_s)
    return replace(lyrics, lines=lines)


def _timed(text: str, start: float, end: float) -> LyricLine:
    words = words_of(text)
    weights = [max(1, len(letters(w))) for w in words]
    total, t, timed = sum(weights), start, []
    for w, n in zip(words, weights):
        d = (end - start) * n / total
        timed.append(LyricWord(w, _r(t), _r(t + d)))
        t += d
    return LyricLine(text, timed, _r(start), _r(end), False, None, False)


def _add(x, d):
    return None if x is None else _r(x + d)


def _r(x):
    return round(float(x), 3)
