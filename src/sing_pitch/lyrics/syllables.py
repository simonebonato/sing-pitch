"""Where the syllables of a word start, from its letters alone (pure Python, no dictionary, no dependency).

A rule of thumb, good enough for singing: a syllable is a group of vowels with the consonants around it. Between two
vowel groups one consonant goes with the next syllable (to-day), two or more are split after the first unless the last
two make a usual onset (ba-by, zom-bie, ev-ery, a-pril). A final "e" after a consonant is silent in English (love,
time) and counts as a syllable in Italian (a-mo-re), so `silent_e` is a switch: lyrics_are_italian decides it for a
whole song. The times of the syllables are never guessed here: build.py takes them from where the aligner placed each
syllable's first letter."""
from __future__ import annotations

VOWELS = set("aeiouy")
# usual two-letter onsets: the pair stays together with the vowel after it (a-pril, ba-by). s-clusters are left out:
# sung "yes-ter-day", "mon-ster".
_ONSETS = {"bl", "br", "ch", "cl", "cr", "dr", "fl", "fr", "gh", "gl", "gr", "pl", "pr", "ph", "sh", "th", "tr", "tw",
           "wh", "gn"}


def lyrics_are_italian(words) -> bool:
    """A guess from the endings of the song's words: Italian words end in a, i, o far more often than English ones do
    (about 55 % against 15-20 %). When it is true a final "e" is a syllable of its own."""
    ends = [w[-1] for w in words if len(w) >= 2]
    return bool(ends) and sum(c in "aio" for c in ends) / len(ends) >= 0.4


def _is_vowel(word: str, i: int) -> bool:
    c = word[i]
    if c not in VOWELS:
        return False
    if c == "y" and i == 0 and len(word) > 1 and word[1] in VOWELS:      # yes, you
        return False
    if c == "u" and i > 0 and word[i - 1] == "q" and i + 1 < len(word) and word[i + 1] in VOWELS:   # qu-ando
        return False
    return True


def _groups(word: str) -> list[tuple[int, int]]:
    """The vowel groups of the word as [first, last + 1)."""
    out, i = [], 0
    while i < len(word):
        if _is_vowel(word, i):
            j = i
            while j < len(word) and _is_vowel(word, j):
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _silent_ending(word: str, a: int) -> bool:
    """Is the last vowel group, word[a:], a silent English ending: love, time, loved, makes (not wanted, kisses,
    people)?"""
    tail, before = word[a:], word[a - 1] if a else ""
    if before in VOWELS or not before or before == "'":
        return False
    if tail == "e":
        return not (before == "l" and a >= 2 and word[a - 2] not in VOWELS)           # peo-ple, lit-tle
    if tail == "ed":
        return before not in "td"
    if tail == "es":
        return before not in "sxzcgh"
    return False


def syllable_starts(word: str, silent_e: bool = True) -> list[int]:
    """The index in `word` (lower case letters a-z and the apostrophe, as text.letters gives them) where each syllable
    starts; the first is always 0. [0] for a word with no vowel (hmm)."""
    groups = _groups(word)
    if silent_e and len(groups) > 1 and _silent_ending(word, groups[-1][0]):
        groups.pop()
    starts = [0]
    for (_, end), (nxt, _) in zip(groups, groups[1:]):
        gap = nxt - end
        if gap <= 1 or word[nxt - 2:nxt] not in _ONSETS:
            starts.append(end if gap <= 1 else nxt - 1)       # to-day: one consonant goes with the next syllable;
        else:                                                    # zom-bie: of two or more the last one does
            starts.append(nxt - 2)                               # ...unless the last two are an onset (a-pril)
    return starts
