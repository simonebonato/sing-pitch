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


def held_gil_run(monkeypatch, late_at_end_ms=None):
    """The held-GIL run of the deadline test: GIL held 150 ms at 0.5 s, deadlines 20 ms (out) / 60 ms (mic), 1 s of app
    time at scale 1. Returns the run and `seen`, one entry per hub step: (how late it ran, output open, mic open).

    late_at_end_ms makes the machine slow on purpose near the stop: the hub thread sleeps that long inside one step at
    0.85 s, and the hub then stops the streams itself right after the first on-time mic step that follows, as a UI
    thread that wakes late does on a slow runner. 70 ms loses the next few mic steps, as they
    catch up (the first is about 65 ms late)."""
    seen = []
    step = FakeAudioHub._step
    state = {"slept": False, "after": 0}

    def recording_step(self):
        if late_at_end_ms is not None:
            if state["after"] == 1:                                   # one on-time mic step after the slow one: stop
                for stream in self._outputs + self._inputs:
                    stream.stop()
            elif state["slept"] and self._late_s * 1000 <= 60 and self._inputs:
                state["after"] += 1                                   # delivered mic steps since the slow one
            if not state["slept"] and self._frame / SR >= 0.85:
                state["slept"] = True
                time.sleep(late_at_end_ms / 1000)
        seen.append((self._late_s, bool(self._outputs), bool(self._inputs)))
        step(self)

    monkeypatch.setattr(FakeAudioHub, "_step", recording_step)

    def stall(hub):
        while hub.now_s < 0.5:
            time.sleep(0.002)
        hold_the_gil(150)

    return run("deadline=20:60", seconds=1.0, scale=1.0, during=stall), seen


def lost_steps_the_streams_can_show(seen):
    """(output, mic) lost steps the streams' own timestamps can show, from the record of how late each step ran.

    Output: a lost block is a jump in the DAC times of the callbacks, so it shows once a later callback is made, one is
    enough. Mic: StreamTimeline takes a stamp that is later than its model for a tentative anchor and counts the loss
    only when the next block agrees with that anchor, so a loss shows once two delivered chunks in a row come after it.
    (Chunks that follow a loss one at a time, lost-delivered-lost-delivered, merge into one jump that the next on-time
    chunk confirms: still the last pair of delivered chunks that counts.) Lost steps after that are the hub's, not the
    timeline's to count."""
    out = [late > 0.020 for late, o, _ in seen if o]
    mic = [late > 0.060 for late, _, i in seen if i]
    last_out = max((k for k, lost in enumerate(out) if not lost), default=0)
    last_pair = max((k for k in range(len(mic) - 1) if not mic[k] and not mic[k + 1]), default=0)
    return sum(out[:last_out]), sum(mic[:last_pair])


def check_the_lost_steps(run_result, seen):
    hub, out, mic, dacs, chunks = run_result
    assert hub.lost_out_steps == sum(late > 0.020 and o for late, o, _ in seen)
    assert hub.lost_in_steps == sum(late > 0.060 and i for late, _, i in seen)
    lost_out, lost_in = lost_steps_the_streams_can_show(seen)
    assert sum(dac_jumps(dacs)) == pytest.approx(lost_out * STEP / SR, abs=1e-6)
    assert mic.times.lost_s == pytest.approx(lost_in * STEP / SR, abs=1e-6)
    return lost_out, lost_in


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
    run_result, seen = held_gil_run(monkeypatch)
    hub = run_result[0]
    assert 0.145 < max(late for late, _, _ in seen) < 0.4                     # the hold stopped the hub ~150 ms
    check_the_lost_steps(run_result, seen)
    lost_out = hub.lost_out_steps * STEP / SR
    lost_in = hub.lost_in_steps * STEP / SR
    assert lost_out >= 0.125 - STEP / SR and lost_in >= 0.085 - STEP / SR     # at least 150 - 20 / 150 - 60 ms
    assert lost_out - lost_in >= 0.040 - 2 * STEP / SR                        # the mic waits 40 ms longer


def test_a_slow_step_at_the_stop_leaves_a_loss_no_timeline_can_show(monkeypatch):
    """The hub thread runs late on purpose near the stop (70 ms: a few more mic steps lost and several more output steps),
    and the streams stop one on-time step later. The lost mic steps have one chunk after them, not the two that confirm them,
    and the lost output steps have no callback after them: the hub counts them, the timelines cannot, and the exact
    expectation still holds."""
    run_result, seen = held_gil_run(monkeypatch, late_at_end_ms=70)
    hub = run_result[0]
    lost_out, lost_in = check_the_lost_steps(run_result, seen)
    assert hub.lost_in_steps - lost_in >= 1 and hub.lost_out_steps - lost_out >= 1    # the slow step really cost some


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
