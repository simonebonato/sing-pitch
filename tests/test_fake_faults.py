"""The fake hardware's faults (#49) do what a real device does under load, and its timestamps tell the truth."""
import time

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


def test_an_underflow_is_silence_the_dac_time_shows_and_the_frame_count_does_not():
    hub, out, mic, dacs, _ = run("underflow=0.5:40")
    jumps = dac_jumps(dacs)
    assert len(jumps) >= 2 and np.allclose(jumps, 8 * STEP / SR, atol=1e-6)      # 40 ms -> whole steps (42.7 ms)
    assert out.played.glitches == len(jumps)                                     # the truth agrees
    assert 8 * len(jumps) <= hub.lost_out_steps <= 8 * (len(jumps) + 1)          # a loss at the stop shows no jump
    assert mic.times.glitches == 0                                               # the mic heard on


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


def lost_by_deadline(late_s, deadline_ms):
    """The hub's own rule (FakeAudioHub._step): a step that runs more than the deadline late is lost."""
    return late_s * 1000 > deadline_ms


def held_gil_run(monkeypatch, slow_step_ms=None):
    """The held-GIL run of the deadline test: GIL held 150 ms at 0.5 s, deadlines DEADLINE_OUT_MS / DEADLINE_IN_MS, 1 s
    of app time at scale 1. Returns the run, `seen` (one entry per hub step: how late it ran, output open, mic open)
    and `forced_stops` (one entry per forced stop: the number of steps run before it).

    slow_step_ms makes the machine slow on purpose near the stop. The hub thread sleeps that long inside one step at
    0.85 s. The sleep comes after that step's lateness is set, so the step after it is about slow_step_ms late (less
    one 5.3 ms step), and the steps that follow catch up. The hub stops both streams itself, once, right after the
    first on-time mic step that follows, as a UI thread that wakes late does on a slow runner."""
    seen, forced_stops = [], []
    step = FakeAudioHub._step
    state = {"slept": False, "on_time_after": 0}

    def recording_step(self):
        if slow_step_ms is not None:
            if state["on_time_after"] == 1 and not forced_stops:      # one on-time mic step after the slow one: stop
                forced_stops.append(len(seen))
                for stream in self._outputs + self._inputs:
                    stream.stop()
            if state["slept"] and self._inputs and not lost_by_deadline(self._late_s, DEADLINE_IN_MS):
                state["on_time_after"] += 1                           # delivered mic steps since the slow one
            if not state["slept"] and self._frame / SR >= 0.85:
                state["slept"] = True
                time.sleep(slow_step_ms / 1000)
        seen.append((self._late_s, bool(self._outputs), bool(self._inputs)))
        step(self)

    monkeypatch.setattr(FakeAudioHub, "_step", recording_step)

    def stall(hub):
        while hub.now_s < 0.5:
            time.sleep(0.002)
        hold_the_gil(150)

    return run(DEADLINES, seconds=1.0, scale=1.0, during=stall), seen, forced_stops


def lost_steps_the_streams_can_show(seen):
    """(output, mic) lost steps the streams' own timestamps can show, from the record of how late each step ran.

    Output: a lost block is a jump in the DAC times of the callbacks, so it shows once a later callback is made, one is
    enough. Mic: StreamTimeline takes a stamp that is later than its model for a tentative anchor and counts the loss
    only when the next block agrees with that anchor, so a loss shows once two delivered chunks in a row come after it.
    (Chunks that follow a loss one at a time, lost-delivered-lost-delivered, merge into one jump that the next on-time
    chunk confirms: still the last pair of delivered chunks that counts.) Lost steps after that are the hub's, not the
    timeline's to count."""
    out_lost = [lost_by_deadline(late, DEADLINE_OUT_MS) for late, out_open, _ in seen if out_open]
    in_lost = [lost_by_deadline(late, DEADLINE_IN_MS) for late, _, in_open in seen if in_open]
    last_out = max((k for k, lost in enumerate(out_lost) if not lost), default=0)
    last_pair = max((k for k in range(len(in_lost) - 1) if not in_lost[k] and not in_lost[k + 1]), default=0)
    return sum(out_lost[:last_out]), sum(in_lost[:last_pair])


def check_the_lost_steps(run_result, seen):
    hub, out, mic, dacs, chunks = run_result
    assert hub.lost_out_steps == sum(lost_by_deadline(late, DEADLINE_OUT_MS) and out_open
                                     for late, out_open, _ in seen)
    assert hub.lost_in_steps == sum(lost_by_deadline(late, DEADLINE_IN_MS) and in_open for late, _, in_open in seen)
    shown_out, shown_in = lost_steps_the_streams_can_show(seen)
    assert sum(dac_jumps(dacs)) == pytest.approx(shown_out * STEP / SR, abs=1e-6)
    assert mic.times.lost_s == pytest.approx(shown_in * STEP / SR, abs=1e-6)
    return shown_out, shown_in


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
    assert 0.145 < max(late for late, _, _ in seen) < 0.4                     # the hold stopped the hub ~150 ms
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
    shown_out, shown_in = check_the_lost_steps(run_result, seen)
    assert hub.lost_in_steps - shown_in >= 1 and hub.lost_out_steps - shown_out >= 1    # the slow step really cost some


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
