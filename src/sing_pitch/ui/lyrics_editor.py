"""The Lyrics editor: a window beside the main one, opened by a double-click on the Lyrics row, to move lines earlier or
later, mark lines not sung in this version (or sung after all), and fix a line's text (lyrics/edit.py). It does not
block the main window: the song can play, or a Take run, while lines are moved, and every change shows in the Lyrics
row at once. Save writes lyrics.json, and so does closing: no question that would stop the app closing (or a test);
Revert goes back to what was last saved."""
from __future__ import annotations

import types
import weakref
from pathlib import Path
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets

from ..lyrics import edit, store
from ..lyrics.store import Lyrics

STEP_S = 0.1                 # what one press of Earlier / Later moves by default
STATE = {"ok": "", "doubtful": "doubtful", "skipped": "not sung"}


def _clock(s: float | None) -> str:
    if s is None:
        return "—"
    return f"{int(s // 60)}:{s % 60:05.2f}"


class LyricsEditor(QtWidgets.QWidget):
    def __init__(self, title: str, song_dir: Path, lyrics: Lyrics, on_change: Callable[[Lyrics], None],
                 parent: QtWidgets.QWidget | None = None):
        super().__init__(parent, QtCore.Qt.Window)
        self.setWindowTitle(f"Lyrics — {title}")
        self._dir = Path(song_dir)
        # weakly: the editor is the window's child and must never keep it alive (as _FocusKeeper)
        self._on_change = weakref.WeakMethod(on_change) if isinstance(on_change, types.MethodType) else (lambda: on_change)
        self._lyrics, self._saved = lyrics, lyrics
        self._filling = False

        self.table = QtWidgets.QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Start", "Line", ""])
        self.table.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.DoubleClicked | QtWidgets.QAbstractItemView.EditKeyPressed)
        self.table.itemChanged.connect(self._text_edited)
        self.table.setToolTip("Select lines, then move them; double-click a line's text to correct it.")

        self.step_box = QtWidgets.QDoubleSpinBox()
        self.step_box.setRange(0.02, 10.0)
        self.step_box.setSingleStep(0.05)
        self.step_box.setDecimals(2)
        self.step_box.setSuffix(" s")
        self.step_box.setValue(STEP_S)
        self.earlier_button = QtWidgets.QPushButton("◀ Earlier")
        self.later_button = QtWidgets.QPushButton("Later ▶")
        self.not_sung_button = QtWidgets.QPushButton("Not sung")
        self.sung_button = QtWidgets.QPushButton("Sung")
        self.save_button = QtWidgets.QPushButton("Save")
        self.revert_button = QtWidgets.QPushButton("Revert")
        self.revert_button.setToolTip("Undo the changes since the last Save")
        self.close_button = QtWidgets.QPushButton("Close")
        self.earlier_button.clicked.connect(self.earlier)       # bound methods: a lambda would keep self alive
        self.later_button.clicked.connect(self.later)
        self.not_sung_button.clicked.connect(self.mark_not_sung)
        self.sung_button.clicked.connect(self.mark_sung)
        self.save_button.clicked.connect(self.save)
        self.revert_button.clicked.connect(self.revert)
        self.close_button.clicked.connect(self.close)
        self.close_button.setToolTip("Close; the changes are saved")
        self.earlier_button.setToolTip("Move the selected lines earlier (Ctrl+Left)")
        self.later_button.setToolTip("Move the selected lines later (Ctrl+Right)")
        self.not_sung_button.setToolTip("This version does not sing the selected lines: they are not shown")
        self.sung_button.setToolTip("Put the selected lines back, in the gap around them (move them after if needed)")
        for keys, slot in (("Ctrl+Left", self.earlier), ("Ctrl+Right", self.later)):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self).activated.connect(slot)

        row = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("Step"), self.step_box, self.earlier_button, self.later_button, self.not_sung_button,
                  self.sung_button):
            row.addWidget(w)
        row.addStretch(1)
        row.addWidget(self.revert_button)
        row.addWidget(self.save_button)
        row.addWidget(self.close_button)
        self.status = QtWidgets.QLabel()
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.table, 1)
        layout.addLayout(row)
        layout.addWidget(self.status)
        self.resize(760, 560)
        self._fill()

    # --- state ---------------------------------------------------------------------------------------------------
    @property
    def lyrics(self) -> Lyrics:
        return self._lyrics

    @property
    def song_dir(self) -> Path:
        return self._dir

    @property
    def unsaved(self) -> bool:
        return self._lyrics != self._saved

    def selected(self) -> list[int]:
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def select(self, rows) -> None:
        self.table.clearSelection()
        mode = self.table.selectionMode()
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)
        for r in rows:
            self.table.selectRow(r)
        self.table.setSelectionMode(mode)

    # --- changes -----------------------------------------------------------------------------------------------------
    def _apply(self, lyrics: Lyrics) -> None:
        rows = self.selected()
        self._lyrics = lyrics
        self._fill()
        self.select(rows)
        self._tell(lyrics)

    def earlier(self) -> None:
        self._shift(-1)

    def later(self) -> None:
        self._shift(+1)

    def mark_not_sung(self) -> None:
        self._mark(False)

    def mark_sung(self) -> None:
        self._mark(True)

    def _shift(self, sign: int) -> None:
        rows = self.selected()
        if rows:
            self._apply(edit.shift(self._lyrics, rows, sign * self.step_box.value()))

    def _mark(self, sung: bool) -> None:
        rows = self.selected()
        if rows:
            self._apply(edit.set_sung(self._lyrics, rows, sung))

    def _text_edited(self, item: QtWidgets.QTableWidgetItem) -> None:
        if self._filling or item.column() != 1:
            return
        new = edit.set_text(self._lyrics, item.row(), item.text())
        if new != self._lyrics:
            self._apply(new)

    def _tell(self, lyrics: Lyrics) -> None:
        callback = self._on_change()
        if callback is not None:
            callback(lyrics)

    def save(self) -> None:
        store.save(self._dir, self._lyrics)
        self._saved = self._lyrics
        self._show_status()

    def revert(self) -> None:
        if self.unsaved:
            self._apply(self._saved)

    def closeEvent(self, event) -> None:
        if self.unsaved:
            self.save()                           # closing keeps the changes (Revert undoes them before)
        event.accept()

    # --- the table ---------------------------------------------------------------------------------------------------
    def _fill(self) -> None:
        self._filling = True
        try:
            self.table.setRowCount(len(self._lyrics.lines))
            for r, ln in enumerate(self._lyrics.lines):
                state = "skipped" if ln.skipped else "doubtful" if ln.doubtful else "ok"
                cells = (_clock(ln.start_s), ln.text, STATE[state])
                for c, text in enumerate(cells):
                    item = self.table.item(r, c) or QtWidgets.QTableWidgetItem()
                    item.setText(text)
                    flags = QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsEnabled
                    item.setFlags(flags | QtCore.Qt.ItemIsEditable if c == 1 else flags)
                    item.setForeground(QtCore.Qt.gray if state == "skipped" else QtCore.Qt.black)
                    self.table.setItem(r, c, item)
            self.table.resizeColumnToContents(0)
            self.table.resizeColumnToContents(2)
        finally:
            self._filling = False
        self._show_status()

    def _show_status(self) -> None:
        lines = self._lyrics.lines
        skipped = sum(ln.skipped for ln in lines)
        doubtful = sum(ln.doubtful for ln in lines)
        self.status.setText(f"{len(lines)} lines, {skipped} not sung, {doubtful} doubtful"
                            + ("  —  changes not saved" if self.unsaved else ""))

