"""QA driver: run the real MainWindow offscreen on the fake mic and output (testmode.py) and drive it from a script.

    from sing_pitch.qa import QA
    with QA(home, mic="path/to/vocals.wav") as qa:      # or mic="echo"; home = a scratch SING_PITCH_HOME
        qa.set("reference_box", "Melody")
        qa.start_take(at_s=30)                        # Start, the song from 0:30, the file mic from 0:30 too
        qa.wait(60)                                   # 60 s of app time
        qa.stop_take()
        print(qa.summary(), qa.takes()[-1]["pct_in_tune"])

Widgets are addressed by objectName, which is the window's attribute name ("button" = Start/Stop, "pause_button",
"reference_box", "song_box", "loop_box", "guide_slider", ...; see names()). Times are app time: the fake audio
clock, which runs at time_scale x the wall clock."""
from __future__ import annotations

import csv
import time
from pathlib import Path
from typing import Callable

from .testmode import ECHO, FakeMicFactory, Flags, UiStall, build

DEFAULT_TIMEOUT_S = 30.0


def _app():
    from .offscreen import use_offscreen

    use_offscreen()                                            # before the first QApplication
    from PySide6 import QtWidgets

    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class QA:
    """The window on fakes. mic: a wav path (a singer of that file, see testmode.FakeMic), "echo" (hears the
    output mix) or None (the real mic: not for agents). latency_s: how late the mic hears the output; None = the
    latency the window uses for the fake output (settings.json of `home`, else its default), so a file mic is a
    perfect singer. record_output: a wav path written on close() with everything played."""

    def __init__(self, home: Path, mic: str | Path | None = ECHO, latency_s: float | None = None,
                 mic_offset_s: float = 0.0, loop_mic: bool = False, record_output: str | Path | None = None,
                 time_scale: float = 1.0, tracker=None, size: tuple[int, int] = (1200, 700), faults=None):
        self._app = _app()
        from .pitch.swiftf0 import SwiftF0Tracker
        from .ui import MainWindow

        self.home = Path(home)
        flags = Flags(fake_mic=None if mic is None else str(mic), fake_mic_offset=mic_offset_s, fake_mic_loop=loop_mic,
                      fake_latency=latency_s, fake_output=True,
                      record_output=None if record_output is None else str(record_output), fake_faults=faults)
        self._record_output = record_output
        self.hub, self.mic, kwargs = build(flags, self.home, time_scale)
        self._stall = UiStall(self.hub, self.hub.faults) if self.hub.faults.ui_stall_every_s is not None else None
        self.window = MainWindow(tracker or SwiftF0Tracker(), home=self.home, **kwargs)
        self.window.resize(*size)
        self.window.show()
        self._app.processEvents()

    # --- lifetime ---------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """Stop a running Take (it is saved), close the window, stop the fake audio, write the recording."""
        if self.window is None:
            return
        if self.running:
            self.stop_take()
        if self._stall is not None:
            self._stall.stop()
        self.window.close()
        self.window.deleteLater()
        self.window = None
        self._app.processEvents()
        self.hub.close()
        if self._record_output is not None:
            self.hub.write_recording(Path(self._record_output))

    def __enter__(self) -> QA:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- widgets ------------------------------------------------------------------------------------------------------
    def widget(self, name: str):
        from PySide6 import QtWidgets

        found = self.window.findChild(QtWidgets.QWidget, name)
        if found is None:
            raise KeyError(f"no widget named {name!r}; known: {', '.join(self.names())}")
        return found

    def names(self) -> list[str]:
        from PySide6 import QtWidgets

        return sorted(w.objectName() for w in self.window.findChildren(QtWidgets.QWidget) if w.objectName()
                      and not w.objectName().startswith("qt_"))

    def click(self, name: str) -> None:
        """A left click in the middle of the widget, as a mouse would (a disabled widget ignores it)."""
        from PySide6 import QtCore
        from PySide6.QtTest import QTest

        QTest.mouseClick(self.widget(name), QtCore.Qt.LeftButton)
        self._app.processEvents()

    def set(self, name: str, value) -> None:
        """Set a combo box (by its text), check box, slider, spin box or line edit, as a user change would."""
        from PySide6 import QtWidgets

        w = self.widget(name)
        if not w.isEnabled():
            raise RuntimeError(f"{name} is disabled")
        if isinstance(w, QtWidgets.QComboBox):
            at = w.findText(str(value))
            if at < 0:
                raise ValueError(f"{name} has no item {value!r}: {[w.itemText(i) for i in range(w.count())]}")
            w.setCurrentIndex(at)
        elif isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(bool(value))
        elif isinstance(w, (QtWidgets.QSlider, QtWidgets.QSpinBox)):
            w.setValue(int(value))
        elif isinstance(w, QtWidgets.QDoubleSpinBox):
            w.setValue(float(value))
        elif isinstance(w, QtWidgets.QLineEdit):
            w.setText(str(value))
        else:
            raise TypeError(f"cannot set a {type(w).__name__}")
        self._app.processEvents()

    def press(self, key: str) -> None:
        """A key on the window: "Space", "Left", "Right", "L", "+", "-", ... (Qt.Key_<name>, or the character)."""
        from PySide6 import QtCore
        from PySide6.QtTest import QTest

        if len(key) == 1 and not key.isalnum():
            QTest.keyClicks(self.window, key)
        else:
            QTest.keyClick(self.window, getattr(QtCore.Qt, f"Key_{key}"))
        self._app.processEvents()

    def text(self, name: str) -> str:
        return self.widget(name).text()

    # --- time ---------------------------------------------------------------------------------------------------------
    def app_time(self) -> float:
        return self.hub.now_s

    def wait(self, seconds: float) -> None:
        """Let `seconds` of app time pass, running the window's event loop meanwhile."""
        until = self.hub.now_s + seconds
        self.wait_until(lambda: self.hub.now_s >= until, timeout_s=seconds + DEFAULT_TIMEOUT_S)

    def wait_until(self, condition: Callable[[], bool], timeout_s: float = DEFAULT_TIMEOUT_S) -> None:
        """Run the event loop until condition() is true; TimeoutError after timeout_s of app time."""
        until = self.hub.now_s + timeout_s
        while not condition():
            if self.hub.now_s > until:
                raise TimeoutError(f"still waiting after {timeout_s} s of app time")
            self._app.processEvents()
            time.sleep(0.002)
        self._app.processEvents()

    # --- Takes ----------------------------------------------------------------------------------------------------------
    @property
    def running(self) -> bool:
        return self.window._runner is not None

    def start_take(self, at_s: float | None = None) -> None:
        """Click Start with the clock stopped; with at_s, seek the song there before its first block plays and
        start the file mic at the same place (a perfect singer from there on)."""
        if isinstance(self.mic, FakeMicFactory) and not isinstance(self.mic.source, str):
            self.mic.offset_s = 0.0 if at_s is None else float(at_s)
        with self.hub.held():
            self.click("button")
            if not self.running:
                raise RuntimeError(f"the Take did not start: {self.summary()}")
            if at_s is not None:
                self.window.seek(float(at_s))
        self._app.processEvents()

    def stop_take(self) -> None:
        if self.running:
            self.click("button")

    def pause(self) -> None:
        """Space: pause or resume the song."""
        self.press("Space")

    def seek(self, song_s: float) -> None:
        """What a click on the Timeline at song_s does."""
        self.window.timeline.seek_requested.emit(float(song_s))
        self._app.processEvents()

    def move_playhead(self, song_s: float) -> None:
        """What grabbing the Timeline's playhead and moving it to song_s does, still held (not dropped)."""
        line = self.window.timeline._playhead
        line.moving = True
        line.setPos(float(song_s))
        line.sigDragged.emit(line)
        self._app.processEvents()

    def drag_playhead(self, song_s: float) -> None:
        """What grabbing the Timeline's playhead, moving it to song_s and dropping it there does."""
        self.move_playhead(song_s)
        line = self.window.timeline._playhead
        line.moving = False
        line.sigPositionChangeFinished.emit(line)
        self._app.processEvents()

    def preview_at(self) -> float | None:
        """Song time the idle preview stands at (None: no Melody preview). Start begins there when the singer moved it
        (a click, a drag, the arrow keys, Listen) and no Section is set; a set Section's start wins, and a song silent at
        its opening previews one second before its first sung note while Start begins at 0."""
        return self.window.preview_at_s

    @property
    def paused(self) -> bool:
        """The song (of a Take, a Listen or a replay) is paused."""
        return self.window._paused

    @property
    def replaying(self) -> bool:
        """A saved Take is being replayed on the plot."""
        return self.window._replay is not None

    def pass_index(self) -> int | None:
        """The Pass of the loop playing (1 = the first; 0 without a loop); None with no song playing."""
        backing = self.window._backing
        return None if backing is None else backing.pass_index

    def speed_ready(self, percent: int) -> bool:
        """The chosen song's stems at this Speed are prepared and loaded: a Start or Listen at it begins at once."""
        ready = self.window._speed_ready
        return ready is not None and ready[:2] == (self.window.song_box.currentData(), percent)

    @property
    def listening(self) -> bool:
        """Listen is playing the song (no Take: nothing scored or saved)."""
        return self.window._listening

    def note_length_s(self) -> float:
        """The Minimum note length the slider is at, in seconds (math.inf: one note per Phrase)."""
        return self.window._note_length()

    def suggested_note_length_s(self) -> float | None:
        """The length the slider marks as the song's suggestion (None: no mark)."""
        from .ui.main_window import length_of_slider

        mark = self.window.note_length_slider.suggested_value
        return None if mark is None else length_of_slider(mark)

    def mark_section(self, start_s: float, end_s: float) -> None:
        """What a drag across the Timeline from start_s to end_s does: the unsaved mark."""
        self.window.timeline.section_marked.emit(float(start_s), float(end_s))
        self._app.processEvents()

    # --- state ----------------------------------------------------------------------------------------------------------
    def song_position(self) -> float | None:
        """Song time of the Backing (None without a Melody Take running)."""
        backing = self.window._backing
        return None if backing is None else backing.position_s()

    def scored_position(self) -> float | None:
        """Song time of the newest frame the live scoring has tallied (None before the first): what the note verdicts
        are up to. It trails song_position(), by more on a busy machine: a test about verdicts waits on this, so the
        verdicts it reads belong to the song time it checks them against."""
        import numpy as np

        w = self.window
        if w._note_tally is None or w._tallied_t is None:
            return None
        fold = w._fold()
        song = float(w._song_times(fold.to_view(np.array([w._tallied_t])), fold)[0])
        return song if np.isfinite(song) else None

    def summary(self) -> str:
        return self.window.summary_label.text()

    def takes(self) -> list[dict]:
        """Rows of takes.csv, oldest first."""
        path = self.home / "takes.csv"
        if not path.exists():
            return []
        with open(path, newline="") as f:
            return list(csv.DictReader(f))

    def plot_data(self) -> dict:
        """What the plot shows now: voice line (t, midi), reference line (x, midi), the now-line, the x range."""
        import numpy as np

        w = self.window

        def xy(curve):
            x, y = curve.getData()
            return (np.array([]), np.array([])) if x is None else (np.asarray(x), np.asarray(y))

        voice_t, voice_midi = xy(w._curve)
        ref_x, ref_midi = xy(w._ref_curve)
        return dict(voice_t=voice_t, voice_midi=voice_midi, reference_x=ref_x, reference_midi=ref_midi,
                    now=w._now_line.value(), x_range=tuple(w._plot.viewRange()[0]))

    def axis_labels(self) -> list[tuple[float, str]]:
        """The plot's x-axis tick labels as drawn now: (view time of the tick, its m:ss label), left to right."""
        w = self.window
        axis = w._plot.getAxis("bottom")
        lo, hi = w._plot.viewRange()[0]
        out = []
        for spacing, values in axis.tickValues(lo, hi, max(axis.width(), 1.0)):
            out += zip(values, axis.tickStrings(values, 1.0, spacing))
        return sorted((float(v), label) for v, label in out)

    def lyrics_shown(self) -> dict:
        """What the Lyrics row shows now: the line's text (None: no line), the index of the word lit (-1: none yet,
        the number of words: all sung) and whether the line is only coming up (shown dim, nothing lit)."""
        m = self.window._lyrics_view.current
        return dict(line=None if m.line is None else m.line.text, word=m.word, upcoming=m.upcoming)

    def song_heard(self, at: float | None = None) -> float | None:
        """The song time in the headphones now (or at hub time `at`, a hub.now() read earlier), from the fake output's
        own record of which frame it played when (one output latency ago, as display_error_s reads it): the truth the
        window's song clock is measured against. None without a Melody Take or while the song is paused."""
        w = self.window
        runner, backing = w._runner, w._backing
        if runner is None or backing is None:
            return None
        out_latency = runner._latency_s - getattr(runner._source, "latency_s", 0.0)
        frame = self.hub.output_frame_at((self.hub.now() if at is None else at) - out_latency)
        return None if frame is None else backing.song_log.song_time(frame / self.hub.sample_rate)

    def display_error_s(self) -> float | None:
        """Song time the window puts under the centre line minus the song time heard at that same moment (#49). The
        window redraws first; then the now-line is worked out once more, exactly as a redraw does, between two reads of
        the hub clock, so the time a redraw takes is not counted (at time_scale 4 a 10 ms redraw is 40 ms of app time).
        The truth is the fake output's own record of which frame it played when (FakeOutputStream.played); heard =
        played one output latency ago (the configured latency minus the mic's own, as the window assumes). None without
        a Melody Take or before the song is heard."""
        import numpy as np

        w = self.window
        runner, backing = w._runner, w._backing
        if runner is None or backing is None or w._melody is None:
            return None
        w.tick()
        if not w._t:                              # nothing tracked yet: the window draws no now-line either
            return None
        fold = w._fold()
        before = self.hub.now()
        now = fold.to_view(w._now_voice())
        after = self.hub.now()
        drawn = float(w._song_times(np.array([now]), fold)[0])
        out_latency = runner._latency_s - getattr(runner._source, "latency_s", 0.0)
        frame = self.hub.output_frame_at((before + after) / 2 - out_latency)
        song = None if frame is None else backing.song_log.song_time(frame / self.hub.sample_rate)
        return None if song is None or not np.isfinite(drawn) else drawn - song

    def glitches(self) -> dict:
        """Audio glitches of the running Take as the window's clocks saw them: lost output blocks and mic chunks
        (counts and seconds), and the steps the fake hardware actually lost."""
        w = self.window
        out = getattr(w._backing, "output_times", None)
        inp = getattr(getattr(w._runner, "_source", None), "times", None)
        return dict(out=None if out is None else (out.glitches, out.lost_s),
                    inp=None if inp is None else (inp.glitches, inp.lost_s),
                    lost_out_steps=self.hub.lost_out_steps, lost_in_steps=self.hub.lost_in_steps)

    def screenshot(self, path: str | Path) -> Path:
        self._app.processEvents()
        path = Path(path)
        if not self.window.grab().save(str(path)):
            raise OSError(f"could not save {path}")
        return path
