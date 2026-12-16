"""The fake hardware's faults (#49) do what a real device does under load, and its timestamps tell the truth."""
import math
import threading
import time
from contextlib import contextmanager
from enum import Enum
from typing import NamedTuple

import numpy as np
import pytest

from sing_pitch.testmode import FakeAudioHub, FakeMic, Faults, hold_the_gil, parse_flags

SR, STEP = 48000, 256


def test_a_fault_spec_reads_into_faults_and_a_bad_one_is_refused():
    f = Faults.parse("underflow=2:50,overflow=3:20,drift=150,deadline=20:60,ui_stall=1.5:80:sleep")
    assert (f.underflow_every_s, f.underflow_ms, f.overflow_every_s, f.overflow_ms) == (2.0, 50.0, 3.0, 20.0)
    assert (f.drift_ppm, f.deadline_out_ms, f.deadline_in_ms) == (150.0, 20.0, 60.0)
    assert (f.ui_stall_every_s, f.ui_stall_ms, f.ui_stall_gil) == (1.5, 80.0, False)
    assert Faults.parse(None) == Faults() and Faults.parse("deadline=30").deadline_in_ms == 30.0
    with pytest.raises(ValueError):
        Faults.parse("underflow=2")
    assert parse_flags(["--fake-faults", "drift=100"])[0].fake_faults == "drift=100"
    with pytest.raises(SystemExit):
        parse_flags(["--fake-faults", "wobble=3"])


def run(faults, seconds=2.0, scale=20.0, mic=True, during=None):
    """Open one fake output (recording each callback's DAC time) and one fake mic; run `seconds` of app time."""
    hub = FakeAudioHub(time_scale=scale, faults=faults)
    dacs, chunks = [], []
    frames = [0]

    def callback(outdata, n, time_info, status):
        dacs.append((frames[0], time_info.outputBufferDacTime))
        frames[0] += n
        outdata[:] = 0.1

    try:
        with hub.held():
            out = hub.open_output(callback=callback, channels=2, blocksize=1024, samplerate=SR, dtype="float32")
            out.start()
            m = FakeMic(hub, np.zeros(SR * 10, np.float32))
            if mic:
                m.start(chunks.append)
        if during is not None:
            during(hub)
        while hub.now_s < seconds:
            time.sleep(0.005)
        out.stop(), m.stop()
    finally:
        hub.close()
    return hub, out, m, dacs, chunks


def dac_jumps(dacs):
    """DAC time steps beyond what the frames between them take: the silences the output played."""
    f = np.array([d[0] for d in dacs], float) / SR
    t = np.array([d[1] for d in dacs])
    jump = np.diff(t) - np.diff(f)
    return jump[jump > 1e-4]


def test_an_overflow_is_mic_audio_never_delivered_and_its_timestamps_show_the_gap():
    hub, out, mic, dacs, chunks = run("overflow=0.5:20")
    assert mic.times.glitches >= 2 and mic.times.lost_s == pytest.approx(4 * STEP / SR * mic.times.glitches)
    unstamped = hub.lost_in_steps * STEP / SR - mic.times.lost_s                  # a loss at the stop shows no gap
    assert -1e-9 <= unstamped <= 4 * STEP / SR + 1e-9
    assert all(len(c) == STEP for c in chunks)
    assert len(dac_jumps(dacs)) == 0


def test_drift_makes_the_output_play_more_frames_than_the_mic_hears():
    hub, out, mic, dacs, chunks = run("drift=2000", seconds=3.0)
    played = out._played
    heard = sum(len(c) for c in chunks)
    assert played / heard == pytest.approx(1.002, abs=2e-4)
    f = np.array([d[0] for d in dacs], float)
    t = np.array([d[1] for d in dacs])
    assert np.polyfit(t, f / SR, 1)[0] == pytest.approx(1.002, abs=1e-5)       # the DAC times say so too


DEADLINE_OUT_MS, DEADLINE_IN_MS = 20, 60            # the real-time deadlines of the held-GIL tests (output, mic)
DEADLINES = f"deadline={DEADLINE_OUT_MS}:{DEADLINE_IN_MS}"
UNDERFLOW_EVERY_S, UNDERFLOW_MS = 0.5, 40           # the underflow test's fault
UNDERFLOW_STEPS = math.ceil(UNDERFLOW_MS / 1000 * SR / STEP)       # 40 ms is 7.5 steps: 8 are lost (as _Periodic)
UNDERFLOW_RUNS = 4                                  # in 2 s of app time, the 4th one starts at 2.0 s: at the stop
CLOCK_GAP_S = 0.003                                 # the sleep between the two reads of the hub clock
HELD_UP_AT_S = 0.1                                  # the clock tests hold the hub thread at its first step after this
ON_TIME_SCALE = 0.01                                # the on-time clock test runs slow: 533 ms of wall time per step
HELD_UP_STEPS = 2.5                                 # steps of wall time that pass while it is held (CI saw 2.3 steps)
CATCH_UP_TIMEOUT_S = 5.0


class HubStep(NamedTuple):
    """What the rules say about one hub step: lost on the output, lost on the mic, and which streams were open."""
    lost_out: bool
    lost_in: bool
    out_open: bool
    in_open: bool
    late_s: float                      # how late the step ran (app seconds)


def lost_by_deadline(late_s, deadline_ms):
    """The hub's own rule (FakeAudioHub._step): a step that runs more than the deadline late is lost."""
    return late_s * 1000 > deadline_ms


def record_the_steps(monkeypatch, rules, before_step=None):
    """Wrap the hub's step to record one HubStep per hub step, in `seen`. rules(hub) gives (lost_out, lost_in) for the
    step about to run (computed here from the fault's spec, not read from the hub's count). before_step(hub, seen) runs
    first and may stop the streams, so that the HubStep records them closed."""
    seen = []
    step = FakeAudioHub._step

    def recording_step(self):
        if before_step is not None:
            before_step(self, seen)
        seen.append(HubStep(*rules(self), bool(self._outputs), bool(self._inputs), self._late_s))
        step(self)

    monkeypatch.setattr(FakeAudioHub, "_step", recording_step)
    return seen


def deadline_rules(hub):
    return lost_by_deadline(hub._late_s, DEADLINE_OUT_MS), lost_by_deadline(hub._late_s, DEADLINE_IN_MS)


def underflow_rules(hub):
    """FakeAudioHub's underflow: UNDERFLOW_STEPS steps every UNDERFLOW_EVERY_S of hub frames, from the first step."""
    every = round(UNDERFLOW_EVERY_S * SR)
    return hub._frame >= every and hub._frame % every < UNDERFLOW_STEPS * STEP, False


def held_gil_run(monkeypatch, slow_step_ms=None):
    """The held-GIL run of the deadline test: GIL held 150 ms at 0.5 s, deadlines DEADLINE_OUT_MS / DEADLINE_IN_MS, 1 s
    of app time at scale 1. Returns the run, `seen` (one HubStep per hub step) and `forced_stops` (one entry per forced
    stop: the number of steps run before it).

    slow_step_ms makes the machine slow on purpose near the stop. The hub thread sleeps that long inside one step at
    0.85 s. The sleep comes after that step's lateness is set, so the step after it is about slow_step_ms late (less
    one 5.3 ms step), and the steps that follow catch up. The hub stops both streams itself, once, right after the
    first on-time mic step that follows, as a UI thread that wakes late does on a slow runner."""
    forced_stops = []
    state = {"slept": False, "on_time_after": 0}

    def slow_then_stop(hub, seen):
        if slow_step_ms is not None:
            if state["on_time_after"] == 1 and not forced_stops:      # one on-time mic step after the slow one: stop
                forced_stops.append(len(seen))
                for stream in hub._outputs + hub._inputs:
                    stream.stop()
            if state["slept"] and hub._inputs and not lost_by_deadline(hub._late_s, DEADLINE_IN_MS):
                state["on_time_after"] += 1                           # delivered mic steps since the slow one
            if not state["slept"] and hub._frame / SR >= 0.85:
                state["slept"] = True
                time.sleep(slow_step_ms / 1000)

    seen = record_the_steps(monkeypatch, deadline_rules, slow_then_stop)

    def stall(hub):
        while hub.now_s < 0.5:
            time.sleep(0.002)
        hold_the_gil(150)

    return run(DEADLINES, seconds=1.0, scale=1.0, during=stall), seen, forced_stops


def underflow_run(monkeypatch, stop_after_played_steps=None):
    """The underflow test's run: 2 s of app time at scale 20, an underflow every UNDERFLOW_EVERY_S.

    stop_after_played_steps puts the stop where the machine's speed otherwise decides it: the hub thread stops both
    streams itself, once the output has played that many steps after the last underflow (UNDERFLOW_RUNS-th) ended. Then
    the run goes on to 2.4 s, so that the main thread never stops first. Returns the run, `seen` and `forced_stops` (one
    entry per forced stop: the number of steps run before it)."""
    forced_stops = []
    state = {"runs": 0, "was_lost": False, "played": 0}

    def stop_after_the_last_underflow(hub, seen):
        lost = underflow_rules(hub)[0] and bool(hub._outputs)
        state["runs"] += lost and not state["was_lost"]
        state["was_lost"] = lost
        if state["runs"] >= UNDERFLOW_RUNS and not lost and hub._outputs:
            if state["played"] == stop_after_played_steps:        # once: the stop empties hub._outputs
                forced_stops.append(len(seen))
                for stream in hub._outputs + hub._inputs:
                    stream.stop()
            state["played"] += 1

    hook = None if stop_after_played_steps is None else stop_after_the_last_underflow
    seen = record_the_steps(monkeypatch, underflow_rules, hook)
    seconds = 2.0 if stop_after_played_steps is None else 2.4
    return run(f"underflow={UNDERFLOW_EVERY_S}:{UNDERFLOW_MS}", seconds=seconds), seen, forced_stops


def late_start_run(monkeypatch, late_steps):
    """A run whose first `late_steps` steps with streams open run 100 ms late, as a thread that wakes late does on a
    slow runner (macOS CI: the first step ran 24.9 ms late, past the 20 ms output deadline). The hub's lateness is set
    in the recorder's before-step hook, so the record and the hub see the same number. Both deadlines are passed (the
    mic's is 60 ms), so the output and the mic each lose those steps before they have played or delivered any. Returns
    the run, `seen` and `forced` (the index in `seen` of each step forced late)."""
    forced = []

    def late(hub, seen):
        if hub._outputs and hub._inputs and len(forced) < late_steps:
            hub._late_s = 0.1
            forced.append(len(seen))

    seen = record_the_steps(monkeypatch, deadline_rules, late)
    return run(DEADLINES, seconds=0.3, scale=1.0), seen, forced


class ClockCounts(NamedTuple):
    """The lost steps that count, and the glitches, each clock can show, from a record of the steps."""
    dac_lost: int          # lost output steps the callbacks' DAC times jump over
    dac_jumps: int         # how many separate jumps those are
    played_lost: int       # lost output steps in the output's own StreamTimeline (out.played)
    played_glitches: int
    mic_lost: int          # lost mic steps in the mic's StreamTimeline (mic.times)
    mic_glitches: int


def between_first_and_last_played(lost, delivered_in_a_row):
    """The flags of `lost` a clock can show: after the first played step (a loss needs a step before it that anchors
    the clock) and before the last `delivered_in_a_row` played steps in a row (the ones that show it)."""
    first = next((i for i, flag in enumerate(lost) if not flag), len(lost))
    last = max((i for i in range(len(lost) - delivered_in_a_row + 1) if not any(lost[i:i + delivered_in_a_row])),
               default=0)
    return lost[first:last]


def runs_of(lost):
    """Separate runs of lost steps (each one is a jump in DAC times)."""
    return sum(flag and (i == 0 or not lost[i - 1]) for i, flag in enumerate(lost))


def glitches_of(lost):
    """Glitches StreamTimeline counts: runs of lost steps, but lost steps with a single delivered step between them are
    one jump (tests/test_stream_timeline.py)."""
    return sum(flag and not any(lost[max(0, i - 2):i]) for i, flag in enumerate(lost))


def lost_steps_the_streams_can_show(seen):
    """What the clocks of the streams can show of the lost steps in the record `seen`, from the lost steps alone.

    Output, DAC times: a lost block is a jump between two callbacks, so it shows once a later callback is made: one
    played step after it is enough. Output, StreamTimeline and mic, StreamTimeline: the first stamp after a loss is a
    tentative anchor and the next one that agrees with it confirms the loss, so a loss shows once two played steps in
    a row come after it (a lost step makes no callback and adds no stamp). Lost steps after that are the hub's, not the
    clocks' to count. So are lost steps before the first played step: a DAC jump needs a callback before it, and the
    first stamp of a StreamTimeline only anchors. A run of lost steps at the start or the stop, or a stop one played
    step after one, is therefore not an error of the clock."""
    out_lost = [step.lost_out for step in seen if step.out_open]
    in_lost = [step.lost_in for step in seen if step.in_open]
    dac = between_first_and_last_played(out_lost, 1)
    timeline = between_first_and_last_played(out_lost, 2)
    mic = between_first_and_last_played(in_lost, 2)
    return ClockCounts(sum(dac), runs_of(dac), sum(timeline), glitches_of(timeline), sum(mic), glitches_of(mic))


def check_the_lost_steps(run_result, seen):
    """The hub's own counts equal the record's, and every clock shows exactly the steps it can (see
    lost_steps_the_streams_can_show)."""
    hub, out, mic, dacs, chunks = run_result
    assert hub.lost_out_steps == sum(step.lost_out and step.out_open for step in seen)
    assert hub.lost_in_steps == sum(step.lost_in and step.in_open for step in seen)
    counts = lost_steps_the_streams_can_show(seen)
    assert sum(dac_jumps(dacs)) == pytest.approx(counts.dac_lost * STEP / SR, abs=1e-6)
    assert len(dac_jumps(dacs)) == counts.dac_jumps
    assert (out.played.lost_s, out.played.glitches) == (pytest.approx(counts.played_lost * STEP / SR, abs=1e-6),
                                                        counts.played_glitches)
    assert (mic.times.lost_s, mic.times.glitches) == (pytest.approx(counts.mic_lost * STEP / SR, abs=1e-6),
                                                      counts.mic_glitches)
    return counts


def test_an_underflow_is_silence_the_dac_time_shows_and_the_frame_count_does_not(monkeypatch):
    """Every UNDERFLOW_EVERY_S the output plays UNDERFLOW_STEPS steps of silence and its stream stands still. The
    callbacks' DAC times jump over each silence by exactly UNDERFLOW_STEPS steps, the output's own StreamTimeline counts
    it as a glitch, and the mic hears on.

    What each clock can show of the last underflow depends on where the stop lands, and on a slow or busy machine the
    stop lands later (the main thread polls every 5 ms, about 19 steps of app time at this scale). The DAC times show an
    underflow once one callback follows it, StreamTimeline once two played steps follow it. With the stop one played
    step after the 4th underflow there are 4 jumps and 3 glitches, which is no error. The expected counts therefore
    come from the record of every step, so that a miscount in the middle of the run still fails, and the lost steps are
    the hub's count exactly (check_the_lost_steps)."""
    run_result, seen, _ = underflow_run(monkeypatch)
    hub, out, mic, dacs, _ = run_result
    jumps = dac_jumps(dacs)
    assert len(jumps) >= 2 and np.allclose(jumps, UNDERFLOW_STEPS * STEP / SR, atol=1e-6)   # 40 ms -> whole steps
    counts = check_the_lost_steps(run_result, seen)
    assert counts.dac_jumps >= 2 and counts.played_glitches >= 2
    assert counts.dac_lost == UNDERFLOW_STEPS * counts.dac_jumps
    assert mic.times.glitches == 0                                                 # the mic heard on


@pytest.mark.parametrize("stop_after_played_steps, expected_jumps, expected_glitches",
                         [(0, 3, 3), (1, 4, 3), (2, 4, 4)])
def test_the_stop_after_the_last_underflow_decides_what_the_clocks_can_show(monkeypatch, stop_after_played_steps,
                                                                              expected_jumps, expected_glitches):
    """The stop forced where a slow machine puts it: right after the 4th underflow (no callback after it, so no jump
    and no glitch for it), one played step after it (a jump, still no glitch: the 3 / 4 of the failing CI runs), two
    played steps after it (both). The numbers are written out here, and the record has to agree with them."""
    run_result, seen, forced_stops = underflow_run(monkeypatch, stop_after_played_steps)
    hub, out, mic, dacs, _ = run_result
    assert len(forced_stops) == 1                                             # the stop really came, from the hub
    assert (len(dac_jumps(dacs)), out.played.glitches) == (expected_jumps, expected_glitches)
    counts = check_the_lost_steps(run_result, seen)
    assert (counts.dac_jumps, counts.played_glitches) == (expected_jumps, expected_glitches)
    assert hub.lost_out_steps == UNDERFLOW_STEPS * UNDERFLOW_RUNS and mic.times.glitches == 0


def test_a_deadline_turns_a_held_gil_into_lost_blocks_on_both_sides(monkeypatch):
    """The UI thread holds the GIL 150 ms (app time at scale 1): the hub cannot run, and once it can, the output steps
    more than 20 ms late and the mic steps more than 60 ms late are lost, as the device would have lost them.

    Checked against how late each step really ran, not against a fixed 40 ms between the two sides: the hub runs the
    missed steps back to back, so on a slow machine (CI) they catch up more slowly and more of them pass each deadline.
    (macOS CI: 53 and 64 ms between the sides where a fast Mac gives 40.)

    The streams can only show the lost steps that a later delivery follows (lost_steps_the_streams_can_show): the output
    one later callback, the mic two chunks in a row, because StreamTimeline confirms a jump with the next block. A slow
    machine can end the run inside a loss (macOS CI: the mic timeline one step short of the hub's count), so the
    expected counts come from the record and never from the hub's total."""
    run_result, seen, _ = held_gil_run(monkeypatch)
    hub = run_result[0]
    assert 0.145 < max(step.late_s for step in seen) < 0.4                     # the hold stopped the hub ~150 ms
    check_the_lost_steps(run_result, seen)
    lost_out_s = hub.lost_out_steps * STEP / SR
    lost_in_s = hub.lost_in_steps * STEP / SR
    assert lost_out_s >= 0.125 - STEP / SR and lost_in_s >= 0.085 - STEP / SR     # at least 150 - 20 / 150 - 60 ms
    assert lost_out_s - lost_in_s >= 0.040 - 2 * STEP / SR                        # the mic waits 40 ms longer


def test_a_slow_step_at_the_stop_leaves_a_loss_no_timeline_can_show(monkeypatch):
    """The hub thread sleeps 100 ms inside one step at 0.85 s, so the next step runs about 100 ms late and the steps
    after it catch up, 5 ms a step. The mic steps more than 60 ms late are lost (about 8 on a fast Mac) and so are the
    output steps more than 20 ms late (about 9 more than the streams show). The hub then stops the streams, once,
    after the first on-time mic step. The lost mic steps have one chunk after them, not the two that confirm them, and
    the lost output steps have no callback after them: the hub counts them, the timelines cannot, and the exact
    expectation still holds.

    The 40 ms margin of the sleep over the deadline keeps a slow runner from ending the loss early. A runner so slow
    that the hub never gets back under 60 ms never reaches the stop: forced_stops then fails the test, so it cannot
    pass without the scenario it is built for."""
    run_result, seen, forced_stops = held_gil_run(monkeypatch, slow_step_ms=100)
    hub = run_result[0]
    assert len(forced_stops) == 1                                             # the stop really came, from the hub
    counts = check_the_lost_steps(run_result, seen)
    assert hub.lost_in_steps > counts.mic_lost and hub.lost_out_steps > counts.dac_lost     # the slow step cost some


@pytest.mark.parametrize("late_steps", [1, 2])
def test_a_loss_before_the_first_played_step_is_in_no_clock(monkeypatch, late_steps):
    """The first steps with the streams open run late and are lost, before the output has played or the mic delivered
    anything. The hub counts them. No clock can show them: a DAC jump needs a callback before it and after it, and the
    first stamp of a StreamTimeline only anchors it (a lost step adds no stamp). The first steps of macOS CI run
    15c3a17 were such a loss, one step short in the DAC times against a count that included it."""
    run_result, seen, forced = late_start_run(monkeypatch, late_steps)
    hub, out, mic, dacs, _ = run_result
    assert len(forced) == late_steps and all(seen[i].lost_out and seen[i].lost_in and seen[i].out_open for i in forced)
    counts = check_the_lost_steps(run_result, seen)
    assert hub.lost_out_steps >= late_steps and hub.lost_in_steps >= late_steps
    assert counts.dac_lost <= hub.lost_out_steps - late_steps and counts.mic_lost <= hub.lost_in_steps - late_steps


def test_the_rule_leaves_out_the_losses_before_the_first_played_step_and_after_the_last_it_can_confirm():
    def steps(flags):          # L = lost, p = played; both streams open
        return [HubStep(c == "L", c == "L", True, True, 0.0) for c in flags]

    assert lost_steps_the_streams_can_show(steps("LLpppp")) == ClockCounts(0, 0, 0, 0, 0, 0)
    assert lost_steps_the_streams_can_show(steps("LppLLppp")) == ClockCounts(2, 1, 2, 1, 2, 1)
    assert lost_steps_the_streams_can_show(steps("LppLLpL")) == ClockCounts(2, 1, 0, 0, 0, 0)


def test_without_faults_a_held_gil_loses_nothing():
    def stall(hub):
        hold_the_gil(100)

    hub, out, mic, dacs, chunks = run(None, seconds=0.5, scale=1.0, during=stall)
    assert hub.lost_out_steps == hub.lost_in_steps == 0 and len(dac_jumps(dacs)) == 0


class ClockReads(NamedTuple):
    """Two reads of hub.now() and what the hub's own pace and frames say around them. Seconds of app time, except
    wall_s, which is wall time."""
    first_s: float
    second_s: float
    wall_s: float                   # wall time from just before the first read to just after the second
    due_before_first_s: float       # the frame the wall clock said was due just before the first read
    due_after_second_s: float       # the frame the wall clock said was due just after the second read
    frame_before_first_s: float     # the frame the hub had stepped to just before the first read
    late_at_first_read_s: float     # how far the first read sat behind the frame the wall clock said was due
    frame_after_first_s: float      # the frame the hub had stepped to just after the first read
    frame_before_second_s: float    # the frame the hub had stepped to just before the second read

    @property
    def moved_s(self):
        return self.second_s - self.first_s

    @property
    def on_time(self):
        """No step from before the first read to before the second, the first read not held up by the frame behind
        it, the second not held down by the newest frame: both reads are exactly the frame due by the wall clock."""
        return (self.frame_before_first_s == self.frame_before_second_s
                and self.due_before_first_s >= self.frame_before_first_s - STEP / SR
                and self.due_after_second_s < self.frame_before_second_s)

    @property
    def stepped(self):
        """The hub stepped between the two reads (after the first one, before the second)."""
        return self.frame_before_second_s > self.frame_after_first_s


class ClockCase(Enum):
    STEPPED = "the hub stepped between the reads"
    ON_TIME = "no step, and the hub was on time at both reads: now() ran at the wall clock"
    HELD = "no step, and the hub was late (or a step landed inside a read): now() held at one frame"


def due_s(hub, wall_now):
    """The frame the wall clock says is playing at wall_now, from the pace the hub counts from (as now() does)."""
    start, start_frame = hub._pace
    return (start_frame + (wall_now - start) * hub.time_scale * SR) / SR


def read_the_hub_clock_twice(hub, after_first=lambda: None, before_second=lambda: None):
    """Read hub.now(), then CLOCK_GAP_S later read it again. after_first runs right after the first read, before_second
    right before the second.

    The lateness of the first read is measured at the instant just before the call, the same instant the wall time
    starts from. That is exact: now() runs later than that instant, which only makes the frame due at the read
    higher, and the wall time counts the same extra time. The only slack is the time after the second read."""
    wall_start = time.perf_counter()
    due_before_first_s = due_s(hub, wall_start)
    frame_before_first_s = hub._frame / SR
    first_s = hub.now()
    frame_after_first_s = hub._frame / SR
    after_first()
    time.sleep(CLOCK_GAP_S)
    before_second()
    frame_before_second_s = hub._frame / SR
    second_s = hub.now()
    wall_end = time.perf_counter()
    late_s = max(0.0, due_before_first_s - first_s)
    return ClockReads(first_s, second_s, wall_end - wall_start, due_before_first_s, due_s(hub, wall_end),
                      frame_before_first_s, late_s, frame_after_first_s, frame_before_second_s)


def check_the_hub_clock(hub, reads):
    """What the clock promises, and which ClockCase it was checked in (each has its own movement assertion).

    The second read is at most the wall time that really passed after the first, plus how far behind its due frame the
    first read was, not plus one fixed step. now() is the frame due by the wall clock, held between the last frame
    stepped to and one step below it. Under load (the rest of the file running, a busy machine) the hub thread can run
    more than a step late. Then the first read is held at the old frame, far below the frame due, the thread catches up
    before the second read, and the clock moves the wall time plus the whole lag (CI saw 19.8 ms for 7.4 ms of wall,
    2.3 steps). The second read is never ahead of what the hub has played, and at most one step behind the frame it had
    stepped to. The clock must move whenever the hub stepped between the reads. When the hub was on time and did not
    step, it must move by the wall time that passed between the two calls, at least the gap (a clock that returns the
    frame stepped to, with no interpolation, does not move then). Otherwise a stalled hub holds now() at one frame, so
    it may then only not go backwards."""
    assert reads.moved_s <= reads.wall_s * hub.time_scale + reads.late_at_first_read_s + 1e-9
    assert reads.frame_before_second_s - STEP / SR <= reads.second_s <= hub.now_s + 1e-9
    if reads.on_time:
        assert reads.moved_s >= CLOCK_GAP_S * hub.time_scale - 1e-6
        return ClockCase.ON_TIME
    if reads.stepped:
        assert reads.moved_s > 0.0
        return ClockCase.STEPPED
    assert reads.moved_s >= 0.0
    return ClockCase.HELD


@contextmanager
def hub_held_up(monkeypatch, inside_a_step=True, time_scale=1.0):
    """A hub whose thread is held once, at its first step after HELD_UP_AT_S of wall time. Yields the hub and the event
    that lets the thread run on; it is let go at the end whatever happens.

    inside_a_step: the thread is held inside the step, before the frame moves, while HELD_UP_STEPS steps of wall time
    pass, as a thread that is descheduled for a while is on a busy machine: the clock sits far below the frame due.
    Otherwise it is held right after a step, the moment the hub is as on time as it gets: the frame is a step ahead of
    the wall clock, and no step can land while it is held."""
    held, release = threading.Event(), threading.Event()
    held_up = []
    step = FakeAudioHub._step

    def hold_once(hub):
        if not held_up and hub._frame / SR >= HELD_UP_AT_S * time_scale:
            held_up.append(hub._frame)
            held.set()
            release.wait(CATCH_UP_TIMEOUT_S)

    def held_step(hub):
        if inside_a_step:
            hold_once(hub)
        step(hub)
        if not inside_a_step:
            hold_once(hub)

    monkeypatch.setattr(FakeAudioHub, "_step", held_step)
    hub = FakeAudioHub(time_scale=time_scale)
    try:
        assert held.wait(CATCH_UP_TIMEOUT_S) and len(held_up) == 1
        if inside_a_step:
            time.sleep(HELD_UP_STEPS * STEP / SR)
        yield hub, release
    finally:
        release.set()
        hub.close()


def wait_until_the_hub_has_caught_up(hub):
    """Until the hub has stepped to a frame the wall clock has not reached yet (as it is, normally, between steps)."""
    deadline = time.perf_counter() + CATCH_UP_TIMEOUT_S
    while due_s(hub, time.perf_counter()) >= hub._frame / SR:
        assert time.perf_counter() < deadline
        time.sleep(0.0005)


def test_a_hub_thread_more_than_two_steps_late_makes_the_clock_move_by_the_wall_time_plus_the_lag(monkeypatch):
    """The case behind #118: the first read is held at an old frame by a late hub thread, the thread catches up before
    the second read, and the clock moves the wall time plus the lag. The old bound (wall time plus one step) fails here
    unless the reader itself lost more than a step. Whatever the reader lost, the clock moved at least the lag plus the
    gap, whether the second read is at the frame due or held at the newest frame."""
    with hub_held_up(monkeypatch) as (hub, release):
        reads = read_the_hub_clock_twice(hub, release.set, lambda: wait_until_the_hub_has_caught_up(hub))
        assert reads.late_at_first_read_s > 2 * STEP / SR               # the hub really was late at the first read
        assert reads.moved_s >= reads.late_at_first_read_s + CLOCK_GAP_S * hub.time_scale
        assert check_the_hub_clock(hub, reads) is ClockCase.STEPPED


def test_a_hub_thread_stalled_for_the_whole_interval_holds_the_clock_at_one_frame(monkeypatch):
    """The other half of #118: with the hub thread held for the whole gap, no step lands, so both reads are held at
    the same frame (the clock may not move without a step to move it). The test says so, so it cannot pass unchecked."""
    with hub_held_up(monkeypatch) as (hub, release):
        reads = read_the_hub_clock_twice(hub)
        assert reads.late_at_first_read_s > 2 * STEP / SR
        assert check_the_hub_clock(hub, reads) is ClockCase.HELD
        assert reads.second_s == reads.first_s                          # held at the last frame stepped to


def test_a_hub_on_time_between_two_steps_moves_the_clock_by_the_wall_time_that_passed(monkeypatch):
    """What the natural test below only checks when the clock happens to have no step in the gap (about half the runs
    at 3 ms against a 5.3 ms step), made certain: the thread is held right after a step, so the frame is a step ahead of
    the wall clock and nothing steps while the clock is read twice. The run is slowed to ON_TIME_SCALE, so that the
    reader has 533 ms of wall time, not 5 ms, before the wall clock reaches the frame: a slow runner that wakes the
    reader 1.8 ms late (macOS CI saw that at 0.1, a 53 ms window) or 100 ms late still reads on time. The clock must
    then move by the wall time of the gap, no more and no less. A now() that returns the frame stepped to, without
    running between steps, does not move at all and fails here every time. Nothing is retried: a reader that loses
    the whole 533 ms fails the first assert, which names the precondition instead of the clock."""
    with hub_held_up(monkeypatch, inside_a_step=False, time_scale=ON_TIME_SCALE) as (hub, release):
        reads = read_the_hub_clock_twice(hub)
        assert reads.late_at_first_read_s == 0.0, "precondition: the reader lost the whole window before the first read"
        assert check_the_hub_clock(hub, reads) is ClockCase.ON_TIME


def test_the_hub_clock_runs_between_steps_and_matches_the_output_timestamps():
    """Measured against the wall time that really passed (a 3 ms sleep took 27 ms on macOS CI and the clock rightly
    moved 27 ms), plus how far behind its due frame the first read was: see check_the_hub_clock."""
    hub = FakeAudioHub(time_scale=1.0)
    try:
        time.sleep(0.1)
        check_the_hub_clock(hub, read_the_hub_clock_twice(hub))     # asserts what its case calls for
    finally:
        hub.close()
