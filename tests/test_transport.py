"""The Transport's pure core: block request in, audio block + song time of each rendered frame out. No sound card."""
import numpy as np

from sing_pitch.playback.transport import Transport

SR = 1000      # a small rate keeps the numbers readable: frame i of the song is at song time i / 1000 s


def ramp_song(frames: int) -> np.ndarray:
    """A stereo 'song' whose sample value is its own frame index, so every block shows where it came from."""
    return np.stack([np.arange(frames, dtype=np.float32)] * 2, axis=1)


def test_playing_renders_the_song_in_order_with_the_song_time_of_every_frame():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    a, b = tr.render(100), tr.render(100)
    assert np.array_equal(a.audio[:, 0], np.arange(100)) and np.array_equal(b.audio[:, 0], np.arange(100, 200))
    assert np.allclose(b.song_t, np.arange(100, 200) / SR)
    assert tr.position_s == 0.2


def test_a_paused_transport_renders_silence_with_no_song_time_and_resumes_where_it_stopped():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    tr.render(100)
    tr.pause()
    paused = tr.render(50)
    assert not tr.playing and np.all(paused.audio == 0.0) and np.all(np.isnan(paused.song_t))
    assert tr.position_s == 0.1
    tr.play()
    after = tr.render(50)
    assert after.audio[0, 0] == 100.0 and np.isclose(after.song_t[0], 0.1)


def test_the_song_time_log_answers_for_any_output_time_rendered_so_far():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    tr.render(100)                       # output 0.00-0.10 s plays song 0.00-0.10 s
    tr.pause()
    tr.render(200)                       # output 0.10-0.30 s: paused
    tr.play()
    tr.render(100)                       # output 0.30-0.40 s plays song 0.10-0.20 s
    log = tr.log
    assert log.rendered_s == 0.4
    assert np.isclose(log.song_time(0.05), 0.05)
    assert log.song_time(0.2) is None
    assert np.isclose(log.song_time(0.35), 0.15)
    assert np.isclose(log.song_time(-0.02), -0.02)     # before the first block: the first stretch, extended back
    assert np.isclose(log.song_time(0.45), 0.25)       # not rendered yet: the last stretch, extended forward


def test_pause_and_resume_are_reported_as_events_at_the_block_where_they_take_effect():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    assert tr.render(100).events == ()
    tr.pause()
    (ev,) = tr.render(100).events
    assert (ev.kind, ev.output_s, ev.song_t) == ("paused", 0.1, 0.1)
    tr.play()
    (ev,) = tr.render(100).events
    assert (ev.kind, ev.output_s, ev.song_t) == ("resumed", 0.2, 0.1)


def test_gains_mix_backing_and_guide_vocal_and_change_from_the_next_block():
    backing = np.ones((1000, 2), np.float32)
    vocal = np.full((1000, 2), 2.0, np.float32)
    tr = Transport(backing, vocal, sample_rate=SR)
    assert np.allclose(tr.render(10).audio, 1.0)              # default: Backing 1, Guide vocal 0 (off)
    tr.set_gains(0.5, 0.5)
    ramp = tr.render(10).audio[:, 0]
    assert np.isclose(ramp[-1], 0.5 + 1.0) and ramp[0] > 1.0   # ramped within the block, ends on the target
    assert np.allclose(tr.render(10).audio, 1.5)


def test_after_the_song_ends_it_renders_silence_and_says_finished():
    tr = Transport(np.ones((150, 2), np.float32), sample_rate=SR)
    tr.render(100)
    tail = tr.render(100)
    assert np.all(tail.audio[:50] == 1.0) and np.all(tail.audio[50:] == 0.0)
    assert tr.finished and np.isclose(tail.song_t[-1], 0.199)


def test_a_seek_moves_the_song_from_the_next_block_logs_it_and_says_jumped():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    tr.render(100)
    tr.seek(2.0)
    jump = tr.render(100)
    assert jump.audio[0, 0] == 2000.0 and np.isclose(jump.song_t[0], 2.0) and tr.position_s == 2.1
    assert [(e.kind, e.output_s, e.song_t) for e in jump.events] == [("jumped", 0.1, 2.0)]
    assert tr.render(100).events == ()
    assert tr.log.song_time(0.05) == 0.05 and np.isclose(tr.log.song_time(0.15), 2.05)    # before and after


def test_a_seek_clamps_to_the_song_and_works_while_paused():
    tr = Transport(ramp_song(3000), sample_rate=SR)
    tr.pause()
    tr.render(100)
    tr.seek(-5.0)
    assert [e.kind for e in tr.render(10).events] == ["jumped"] and tr.position_s == 0.0
    tr.seek(99.0)
    tr.render(10)
    assert tr.position_s == 3.0 and tr.finished
    tr.seek(1.0)
    tr.play()
    block = tr.render(10)
    assert [e.kind for e in block.events] == ["resumed", "jumped"] and np.isclose(block.song_t[0], 1.0)


# --- Speed: the Transport plays pre-stretched arrays and keeps song time in original seconds -----------------------

def stretched(song: np.ndarray, speed: float) -> np.ndarray:
    """Stand-in for the time-stretcher: frame j of the result is the song's frame j * speed."""
    n = round(len(song) / speed)
    return song[np.minimum(np.round(np.arange(n) * speed).astype(int), len(song) - 1)]


def test_at_70_percent_song_time_advances_seven_tenths_of_a_second_per_output_second():
    song = ramp_song(3000)
    tr = Transport(song, sample_rate=SR)
    tr.set_speed(0.7, stretched(song, 0.7))
    a, b = tr.render(100), tr.render(100)
    assert a.events == ()                                          # set before the first block: no change to report
    assert np.allclose(b.song_t, (70 + np.arange(100) * 0.7) / SR)
    assert np.allclose(b.audio[:, 0], np.round((100 + np.arange(100)) * 0.7))      # the stretched array, in order
    assert np.isclose(tr.position_s, 0.14) and tr.speed == 0.7
    assert np.isclose(tr.log.song_time(0.15), 0.105)
    assert np.isclose(tr.duration_s, 3.0)                          # still the song's own length


def test_a_speed_change_mid_song_continues_from_the_same_song_time_and_is_reported_as_an_event():
    song = ramp_song(3000)
    tr = Transport(song, sample_rate=SR)
    tr.render(200)
    tr.set_speed(0.5, stretched(song, 0.5))
    block = tr.render(100)
    (ev,) = block.events
    assert (ev.kind, ev.output_s, ev.song_t) == ("speed_changed", 0.2, 0.2)
    assert np.isclose(block.song_t[0], 0.2) and np.isclose(block.song_t[1] - block.song_t[0], 0.5 / SR)
    assert np.isclose(tr.position_s, 0.25)
    assert np.isclose(tr.log.song_time(0.1), 0.1) and np.isclose(tr.log.song_time(0.25), 0.225)
    tr.set_speed(1.0, song)
    after = tr.render(10)
    assert np.isclose(after.audio[-1, 0], 259, atol=1) and np.isclose(tr.position_s, 0.26)


def test_the_first_block_after_a_speed_change_crossfades_so_it_does_not_click():
    song = np.ones((3000, 2), np.float32)
    tr = Transport(song, sample_rate=SR)
    tr.render(100)
    tr.set_speed(0.5, np.full((6000, 2), -1.0, np.float32))        # a stretch whose content differs from the old one
    blend = tr.render(100).audio[:, 0]
    assert blend[0] > 0.9 and blend[-1] < -0.9 and np.all(np.diff(blend) < 0)
    assert np.all(tr.render(100).audio == -1.0)


def test_a_speed_change_while_paused_applies_without_sound_and_the_song_ends_by_its_own_length():
    song = ramp_song(300)
    tr = Transport(song, sample_rate=SR)
    tr.render(50)
    tr.pause()
    tr.set_speed(0.5, stretched(song, 0.5))
    tr.render(10)
    tr.play()
    tr.render(10)
    assert not tr.finished and np.isclose(tr.position_s, 0.055)
    while not tr.finished:
        tr.render(100)
    assert tr.position_s >= 0.3




def test_a_speed_asked_for_at_any_point_of_a_render_is_never_lost():
    """set_speed from the UI thread can land while render() runs on the audio thread. Every interleaving is tried:
    the UI call is made at the k-th executed line of render() (for every k), and the Speed asked last must apply."""
    import sys

    import sing_pitch.playback.transport as module

    song = ramp_song(2000)
    slow, fast = stretched(song, 0.5), stretched(song, 0.8)
    k = 0
    while True:
        tr = Transport(song, sample_rate=SR)
        tr.render(10)
        tr.set_speed(0.5, slow)
        seen, fired = [0], [False]

        def tracer(frame, event, arg):
            if frame.f_code.co_filename != module.__file__:
                return tracer
            if event == "line" and not fired[0] and frame.f_code.co_name != "set_speed":
                if seen[0] == k:
                    fired[0] = True
                    tr.set_speed(0.8, fast)        # the UI thread's call lands here
                seen[0] += 1
            return tracer
        sys.settrace(tracer)
        try:
            tr.render(10)
        finally:
            sys.settrace(None)
        if not fired[0]:
            break
        tr.render(10)
        assert tr.speed == 0.8, f"the request made at line {k} of render() was lost"
        k += 1
    assert k > 20


def test_setting_the_speed_that_plays_with_the_same_arrays_changes_nothing():
    song = ramp_song(3000)
    vocal = ramp_song(3000)
    slow = stretched(song, 0.5)
    tr = Transport(song, vocal, sample_rate=SR)
    tr.render(100)
    tr.set_speed(1.0, song, vocal)
    assert tr.render(100).events == ()
    tr.set_speed(0.5, slow)
    assert [e.kind for e in tr.render(100).events] == ["speed_changed"]
    tr.set_speed(0.5, slow)
    assert tr.render(100).events == ()
    tr.set_speed(0.5, stretched(song, 0.5))            # new arrays: a real change
    assert [e.kind for e in tr.render(100).events] == ["speed_changed"]


def test_the_tail_is_one_consistent_reading_even_when_a_stretch_is_appended_while_it_is_read():
    from sing_pitch.playback.transport import SongTimeLog

    class AppendsWhenMeasured(list):
        """The audio thread appends a stretch right after the reader measures the log."""
        armed = False

        def __len__(self):
            n = super().__len__()
            if self.armed:
                self.armed = False
                log.append(500, 10.0 * SR, 2.0)
            return n

    log = SongTimeLog(SR)
    log.append(1000, 0.0, 0.5)                      # 1 s of output at half Speed: song 0 -> 0.5 s
    log._start = AppendsWhenMeasured(log._start)
    log._start.armed = True
    end_s, song_s, rate = log.tail()
    assert (end_s, rate) == (1.0, 0.5) and abs(song_s - 0.5) < 1e-9      # all from the first stretch


def test_pending_seek_is_where_a_jump_not_yet_applied_will_go():
    tr = Transport(np.zeros((48000, 2), np.float32), sample_rate=48000)
    tr.render(480)
    assert tr.pending_seek_s is None
    tr.seek(0.5)
    tr.seek(0.75)
    assert tr.pending_seek_s == 0.75 and tr.position_s == 0.01
    tr.seek(99.0)
    assert tr.pending_seek_s == 1.0                  # clamped to the song
    tr.render(480)
    assert tr.pending_seek_s is None


def test_start_at_begins_the_song_there_with_no_jump_at_any_speed():
    song = ramp_song(3000)
    tr = Transport(song, sample_rate=SR)
    tr.start_at(1.0)
    block = tr.render(100)
    assert block.events == () and np.array_equal(block.audio[:, 0], 1000 + np.arange(100))
    assert np.allclose(block.song_t, (1000 + np.arange(100)) / SR) and tr.log.song_time(0.05) == 1.05
    slow = Transport(song, sample_rate=SR)
    slow.set_speed(0.5, stretched(song, 0.5))
    slow.start_at(1.0)
    block = slow.render(100)
    assert block.events == () and np.allclose(block.song_t, (1000 + np.arange(100) * 0.5) / SR)
    assert np.allclose(block.audio[:, 0], np.round((2000 + np.arange(100)) * 0.5))      # 1.0 s into the stretched song
    clamped = Transport(song, sample_rate=SR)
    clamped.start_at(99.0)
    assert clamped.position_s == 3.0 and clamped.finished
