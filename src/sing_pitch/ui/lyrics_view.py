"""The song's Lyrics in their own row between the plot and the Timeline: the line being sung, its words lit as they are
sung, and the next line under it. The row has a fixed height and asks for no width, and the window shows and hides it
with the Timeline (MainWindow._show_timeline), so no text and no song can change the window's size (#52, #66: a
window that resizes under a running Take breaks the sync, #49).

Times are song times in original-tempo seconds (lyrics.json), the same as the Timeline playhead's: the window passes
the song time heard (the one under the now-line) to show_at()."""
from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from ..lyrics.store import LyricLine, Lyrics

LEAD_S = 0.4            # a line is shown this long before its first word, so the eye is there in time
HOLD_S = 1.2            # ...and kept this long after its last word, unless the next line starts
UPCOMING_S = 4.0        # in a pause, the next line shows (dim) when it starts within this
QUIET_LIT_S = 1.0       # the vocal quiet longer than this is a pause, whatever the word times say (#110)
SUNG = QtGui.QColor("#f2f2f2")
NOW = QtGui.QColor("#f7d046")            # the word being sung
AHEAD = QtGui.QColor("#8a8a8a")
NEXT = QtGui.QColor("#6f6f6f")
BACKDROP = QtGui.QColor("#1e1e1e")      # the plot's background: the row reads as part of it
NO_LYRICS = "No lyrics for this song: sing-pitch lyrics <song> adds them"
NONE_SUNG = "Every line is marked not sung: double-click to correct the lyrics"


@dataclass(frozen=True)
class Moment:
    """What to show at a song time: the current line (None: nothing), the index of its word being sung (-1: none yet,
    len(words): all sung), whether the line is only coming up, and the line after it."""
    line: LyricLine | None
    word: int
    upcoming: bool
    next: LyricLine | None


def moment(lyrics: Lyrics | None, song_s: float, quiet=()) -> Moment:
    """quiet: (start, end) song times where the song's separated vocal is quiet (Melody.quiet_spans). Once it has been
    quiet for QUIET_LIT_S, nobody sings: no word is lit, as in a pause between lines (the aligner places where a word
    starts, and the row lights the last word started, so a word before an instrumental gap stayed lit through it, #110)."""
    if lyrics is None:
        return Moment(None, -1, False, None)
    m = _moment(lyrics, song_s)
    lit = m.line is not None and not m.upcoming and 0 <= m.word < len(m.line.words)
    if not lit or not any(a + QUIET_LIT_S <= song_s < b for a, b in quiet):
        return m                                     # nothing lit (a line's lead-in, all sung): as it was
    ahead = next((w.start_s for w in m.line.words if w.start_s is not None and w.start_s > song_s), None)
    line, nxt = (m.line, m.next) if ahead is not None else (m.next, _after(lyrics, m.next))
    due = ahead if ahead is not None else None if line is None else line.start_s
    if line is None or due - song_s > UPCOMING_S:
        return Moment(None, -1, False, None)
    return Moment(line, -1, True, nxt)


def _placed(lyrics: Lyrics) -> list[LyricLine]:
    return sorted((ln for ln in lyrics.lines if not ln.skipped and ln.start_s is not None),
                  key=lambda ln: ln.start_s)                 # the editor can move a line past the next one


def _after(lyrics: Lyrics, line: LyricLine | None) -> LyricLine | None:
    placed = _placed(lyrics)
    i = next((k for k, ln in enumerate(placed) if ln is line), None)
    return None if i is None or i + 1 >= len(placed) else placed[i + 1]


def _moment(lyrics: Lyrics, song_s: float) -> Moment:
    placed = _placed(lyrics)
    for i, ln in enumerate(placed):
        nxt = placed[i + 1] if i + 1 < len(placed) else None
        until = ln.end_s + HOLD_S if nxt is None else min(ln.end_s + HOLD_S, nxt.start_s - LEAD_S)
        sung = ln.end_s if nxt is None else min(ln.end_s, nxt.start_s)    # a line still sung is kept, but gives way
        if ln.start_s - LEAD_S <= song_s < max(until, sung):              # once the next line starts (#91)
            return Moment(ln, _word_at(ln, song_s), False, nxt)
        if song_s < ln.start_s - LEAD_S:
            if ln.start_s - song_s <= UPCOMING_S:
                return Moment(ln, -1, True, nxt)
            return Moment(None, -1, False, None)
    return Moment(None, -1, False, None)


def _word_at(line: LyricLine, song_s: float) -> int:
    """The word being sung: the last one started (words without a time take their neighbour's)."""
    current = -1
    for i, w in enumerate(line.words):
        if w.start_s is not None and w.start_s <= song_s:
            current = i
    if current >= 0:
        w = line.words[current]
        if w.end_s is not None and song_s >= w.end_s and current == len(line.words) - 1:
            return len(line.words)
    return current


class LyricsStrip(QtWidgets.QWidget):
    edit_requested = QtCore.Signal()          # a double-click: open the Lyrics editor

    def __init__(self):
        super().__init__()
        self._lyrics: Lyrics | None = None
        self._quiet: list[tuple[float, float]] = []      # where the song's vocal is quiet (Melody.quiet_spans)
        self._last_s: float | None = None
        self._moment = Moment(None, -1, False, None)
        self._big, self._small = QtGui.QFont(self.font()), QtGui.QFont(self.font())
        self._big.setPointSizeF(self.font().pointSizeF() * 1.45)
        self._big.setBold(True)
        self._small.setPointSizeF(self.font().pointSizeF() * 1.1)
        big, small = QtGui.QFontMetrics(self._big), QtGui.QFontMetrics(self._small)
        self.setFixedHeight(big.lineSpacing() + small.lineSpacing() + 14)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)   # never asks for width
        self.setToolTip("Double-click to correct the lyrics")

    # --- what to show --------------------------------------------------------------------------------------------
    @property
    def lyrics(self) -> Lyrics | None:
        return self._lyrics

    @property
    def current(self) -> Moment:
        return self._moment

    def set_lyrics(self, lyrics: Lyrics | None, quiet=None) -> None:
        """The chosen song's Lyrics (None: it has none) and where its vocal is quiet (None: the same song, edited: as
        before): shown from the next show_at()."""
        self._lyrics = lyrics
        if quiet is not None:
            self._quiet = list(quiet)
        self._moment = Moment(None, -1, False, None)
        if self._last_s is not None:
            self.show_at(self._last_s)            # edited lyrics show at once, even with the song standing still
        self.update()

    @property
    def hint(self) -> str | None:
        """The text the row shows when no line is due: none, or why there are no lines to show."""
        if self._lyrics is None:
            return NO_LYRICS
        if all(ln.skipped for ln in self._lyrics.lines):
            return NONE_SUNG
        return None

    def show_at(self, song_s: float) -> None:
        self._last_s = song_s
        m = moment(self._lyrics, song_s, self._quiet)
        if m != self._moment:
            self._moment = m
            self.update()

    def mouseDoubleClickEvent(self, event) -> None:
        self.edit_requested.emit()

    # --- drawing -----------------------------------------------------------------------------------------------------
    def paintEvent(self, event) -> None:
        m = self._moment
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.fillRect(self.rect(), BACKDROP)
        if m.line is None:
            hint = self.hint
            if hint is not None:
                p.setFont(self._small)
                p.setPen(NEXT)
                p.drawText(self.rect(), QtCore.Qt.AlignCenter,
                           p.fontMetrics().elidedText(hint, QtCore.Qt.ElideRight, self.width() - 12))
            p.end()
            return
        big = QtGui.QFont(self._big)
        big.setItalic(m.line.doubtful)
        p.setFont(big)
        fm = QtGui.QFontMetrics(big)
        words = [w.text for w in m.line.words]
        widths = [fm.horizontalAdvance(w + " ") for w in words]
        x = max(6, (self.width() - sum(widths)) // 2)
        y = 6 + fm.ascent()
        for i, (w, width) in enumerate(zip(words, widths)):
            if x + width > self.width() - 6:                   # too long for the plot: the rest is cut, with "…"
                p.setPen(AHEAD)
                p.drawText(x, y, "…")
                break
            p.setPen(self._colour(m, i))
            p.drawText(x, y, w)
            x += width
        if m.next is not None and not m.upcoming:
            p.setFont(self._small)
            sm = QtGui.QFontMetrics(self._small)
            text = sm.elidedText(m.next.text, QtCore.Qt.ElideRight, self.width() - 12)
            p.setPen(NEXT)
            p.drawText((self.width() - sm.horizontalAdvance(text)) // 2, y + fm.descent() + 4 + sm.ascent(), text)
        p.end()

    @staticmethod
    def _colour(m: Moment, i: int) -> QtGui.QColor:
        if m.upcoming:
            return AHEAD
        colour = NOW if i == m.word else SUNG if i < m.word else AHEAD
        if m.line.doubtful:
            colour = QtGui.QColor(colour)
            colour.setAlpha(150)
        return colour
