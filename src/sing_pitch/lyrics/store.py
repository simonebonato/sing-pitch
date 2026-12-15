"""A song's Lyrics on disk: lyrics.json in its library folder, written whole (atomic replace) like sections.json.

Times are song times in original-tempo seconds, so they hold at any Speed. A skipped line (not sung in this version
of the song) keeps its text with no times."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

LYRICS = "lyrics.json"
FORMAT = 2                # 2: words carry syllable_starts_s. A format 1 file is still read: word starts only
READABLE = (1, FORMAT)


@dataclass(frozen=True)
class LyricWord:
    text: str                 # as shown, punctuation included
    start_s: float | None     # None: no letter the aligner hears (a "-" or a number), or the line is skipped
    end_s: float | None
    syllable_starts_s: tuple[float, ...] = ()   # where each syllable starts (the aligner's placement of its first letter,
                                                # the first equals start_s); () = not known (format 1, a hand-spread line)


@dataclass(frozen=True)
class LyricLine:
    text: str
    words: list[LyricWord]
    start_s: float | None     # its first timed word; None when skipped
    end_s: float | None
    skipped: bool             # the aligner found it not sung in this version
    confidence: float | None  # mean log-probability of its letters at their frames (higher is surer)
    doubtful: bool            # placed, but the check does not trust it (check.py)


@dataclass(frozen=True)
class Lyrics:
    lines: list[LyricLine]
    source: str               # "lrclib" | "file"
    source_ref: dict          # lrclib: {"id", "artist", "track"}; file: {"name"}
    aligner: str              # the model that placed the lines
    created_at: str
    verdict: str              # "ok" | "check" | "mismatch" (check.py)
    format: int = field(default=FORMAT)


def save(song_dir: Path, lyrics: Lyrics) -> Path:
    path = Path(song_dir) / LYRICS
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(lyrics), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def load(song_dir: Path) -> Lyrics | None:
    """The song's Lyrics, or None when it has none (or a file of a format this version does not know)."""
    path = Path(song_dir) / LYRICS
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    if d.get("format") not in READABLE:
        return None
    d["format"] = FORMAT                      # a format 1 file is a format 2 file with no syllables
    lines = [LyricLine(**{**ln, "words": [_word(w) for w in ln["words"]]}) for ln in d.pop("lines")]
    return Lyrics(lines=lines, **d)


def _word(w: dict) -> LyricWord:
    return LyricWord(**{**w, "syllable_starts_s": tuple(w.get("syllable_starts_s") or ())})
