"""The Minimum note length slider: a QSlider that also marks the song's suggested length (#96) with a small notch under
the groove, so the singer can see it and drag back to it."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets


class NoteLengthSlider(QtWidgets.QSlider):
    def __init__(self, *args):
        super().__init__(QtCore.Qt.Horizontal, *args)
        self.suggested_value: int | None = None          # the slider position of the suggestion; None = no mark

    def set_suggested_value(self, value: int | None) -> None:
        if value != self.suggested_value:
            self.suggested_value = value
            self.update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.suggested_value is None:
            return
        opt = QtWidgets.QStyleOptionSlider()
        self.initStyleOption(opt)
        style = self.style()
        groove = style.subControlRect(QtWidgets.QStyle.CC_Slider, opt, QtWidgets.QStyle.SC_SliderGroove, self)
        handle = style.subControlRect(QtWidgets.QStyle.CC_Slider, opt, QtWidgets.QStyle.SC_SliderHandle, self)
        span = max(1, groove.width() - handle.width())
        x = groove.x() + handle.width() // 2 + QtWidgets.QStyle.sliderPositionFromValue(
            self.minimum(), self.maximum(), self.suggested_value, span)
        y = self.height() - 1
        painter = QtGui.QPainter(self)
        painter.setPen(QtCore.Qt.NoPen)
        painter.setBrush(self.palette().color(QtGui.QPalette.Highlight))
        painter.drawPolygon(QtGui.QPolygon([QtCore.QPoint(x - 4, y), QtCore.QPoint(x + 4, y), QtCore.QPoint(x, y - 6)]))
        painter.end()
