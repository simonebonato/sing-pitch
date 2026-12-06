"""Lyrics text: lines from pasted text or an LRC file, and each word's letters in the aligner's alphabet."""
from __future__ import annotations

import re
import unicodedata

_TIME_TAG = re.compile(r"\[\d+:\d+(?:[.:]\d+)?\]")       # [01:23.45]
_META_TAG = re.compile(r"^\s*\[[a-zA-Z]+:.*\]\s*$")      # [ar:Artist], [length: 3:45] ...
_WORD_TIME = re.compile(r"<\d+:\d+(?:[.:]\d+)?>")         # enhanced LRC: <01:23.45> before a word


def lines_of(text: str) -> list[str]:
    """The sung lines of pasted lyrics or of an LRC file: time and tag markup removed, blank lines dropped."""
    out = []
    for raw in text.splitlines():
        if _META_TAG.match(raw):
            continue
        line = " ".join(_WORD_TIME.sub(" ", _TIME_TAG.sub(" ", raw)).split())
        if line:
            out.append(line)
    return out


def letters(word: str) -> str:
    """The word as the aligner hears it: lower case a-z and the apostrophe, accents taken off (è -> e, ß -> ss),
    every other character dropped. Digits are dropped too: a "2" sung as "two" is not in the text to align."""
    w = unicodedata.normalize("NFKD", word.lower().replace("ß", "ss"))
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z']", "", w).strip("'")


def words_of(line: str) -> list[str]:
    """The words of a line as shown: split on spaces, punctuation kept on the word it belongs to."""
    return line.split()
