"""The fake hardware's faults (#49) do what a real device does under load, and its timestamps tell the truth."""
import math
import time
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


def test_the_hub_clock_runs_between_steps_and_matches_the_output_timestamps():
    """Measured against the wall time that really passed: a 3 ms sleep took 27 ms on macOS CI, and the clock rightly
    moved 27 ms."""
    hub = FakeAudioHub(time_scale=1.0)
    try:
        time.sleep(0.1)
        w0 = time.perf_counter()
        a = hub.now()
        time.sleep(0.003)
        b = hub.now()
        wall = time.perf_counter() - w0
        assert 0.0 < b - a <= wall + STEP / SR          # moves with the wall clock (a may sit up to a step behind)
        assert hub.now_s - STEP / SR <= b <= hub.now_s + 1e-9   # never ahead of what is played
    finally:
        hub.close()
