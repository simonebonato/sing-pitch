"""One rule on every OS (docs/cross-platform.md): the app uses the first host API of audio_backend.PREFERRED the
machine has and lists only its devices; WASAPI streams open with auto_convert. Stand-ins for sounddevice's lists of a
Mac (Core Audio only) and of a Windows laptop (four host APIs, MME the default), as measured on real machines."""
import sys
import types

import pytest

from sing_pitch import audio_backend

MAC_APIS = [dict(name="Core Audio", default_input_device=0, default_output_device=1)]
WINDOWS_APIS = [dict(name="MME", default_input_device=1, default_output_device=3),
                dict(name="Windows DirectSound", default_input_device=5, default_output_device=7),
                dict(name="Windows WASAPI", default_input_device=12, default_output_device=10),
                dict(name="Windows WDM-KS", default_input_device=-1, default_output_device=-1)]
WINDOWS_DEVICES = [dict(index=1, name="Microphone (Realtek(R) Audio)", hostapi=0, max_input_channels=2,
                        max_output_channels=0),
                   dict(index=3, name="Headphones (Realtek(R) Audio)", hostapi=0, max_input_channels=0,
                        max_output_channels=2),
                   dict(index=10, name="Headphones (Realtek(R) Audio)", hostapi=2, max_input_channels=0,
                        max_output_channels=2),
                   dict(index=12, name="Microphone (Realtek(R) Audio)", hostapi=2, max_input_channels=2,
                        max_output_channels=0)]


class FakeSd(types.SimpleNamespace):
    def __init__(self, apis, devices=(), default_hostapi=0):
        super().__init__(default=types.SimpleNamespace(hostapi=default_hostapi, device=(None, None)))
        self._apis, self._devices = apis, list(devices)

    def query_hostapis(self, index=None):
        return self._apis if index is None else self._apis[index]

    def query_devices(self, device=None, kind=None):
        return self._devices if device is None else next(d for d in self._devices if d["index"] == device)

    class WasapiSettings:
        def __init__(self, auto_convert=False):
            self.auto_convert = auto_convert


@pytest.fixture
def fake_sd(monkeypatch):
    def install(apis, devices=(), default_hostapi=0):
        sd = FakeSd(apis, devices, default_hostapi)
        monkeypatch.setitem(sys.modules, "sounddevice", sd)
        monkeypatch.setattr(audio_backend, "_done", False)
        monkeypatch.setattr(audio_backend, "_chosen", None)
        return sd
    return install


def test_on_a_mac_core_audio_is_chosen_and_nothing_changes(fake_sd):
    sd = fake_sd(MAC_APIS, [dict(index=0, name="MacBook Pro Microphone", hostapi=0)])
    assert audio_backend.host_api() == 0
    assert sd.default.device == (None, None)                 # Core Audio already is PortAudio's default
    assert len(audio_backend.devices_of_host_api(sd.query_devices())) == 1
    assert audio_backend.stream_options() == {} and audio_backend.stream_options(0) == {}


def test_on_windows_wasapi_is_chosen_its_devices_listed_and_its_defaults_used(fake_sd):
    sd = fake_sd(WINDOWS_APIS, WINDOWS_DEVICES)
    assert audio_backend.host_api() == 2
    assert sd.default.device == (12, 10)
    assert [d["index"] for d in audio_backend.devices_of_host_api(sd.query_devices())] == [10, 12]


def test_wasapi_streams_open_with_auto_convert_and_others_as_before(fake_sd):
    fake_sd(WINDOWS_APIS, WINDOWS_DEVICES)
    assert audio_backend.stream_options()["extra_settings"].auto_convert       # the default device: WASAPI
    assert audio_backend.stream_options(12)["extra_settings"].auto_convert
    assert audio_backend.stream_options(1) == {}                               # an MME device chosen by index


def test_without_a_preferred_host_api_everything_is_left_to_portaudio(fake_sd):
    sd = fake_sd([dict(name="JACK Audio Connection Kit", default_input_device=0, default_output_device=0)],
                 [dict(index=0, name="system", hostapi=0)])
    assert audio_backend.host_api() is None
    assert audio_backend.devices_of_host_api(sd.query_devices()) == sd.query_devices()
    assert audio_backend.stream_options() == {}


class Restartable(FakeSd):
    """A sounddevice whose device list changes only when PortAudio is restarted, as the real one."""

    def __init__(self, apis, devices=(), default_hostapi=0):
        super().__init__(apis, devices, default_hostapi)
        self.plugged, self.restarts, self._initialized = list(devices), 0, 1

    def _terminate(self):
        if not self._initialized:
            raise RuntimeError("PortAudio not initialized")
        self._devices, self._initialized = None, self._initialized - 1

    def _initialize(self):
        self._devices, self.restarts, self._initialized = list(self.plugged), self.restarts + 1, self._initialized + 1

    def query_devices(self, device=None, kind=None):
        if self._devices is None:
            raise RuntimeError("PortAudio not initialized")
        return super().query_devices(device, kind)


class Stream:
    closed = False


BUDS = dict(index=14, name="Headphones (WF-1000XM5)", hostapi=2, max_input_channels=0, max_output_channels=2)


@pytest.fixture
def restartable(monkeypatch):
    sd = Restartable(WINDOWS_APIS, WINDOWS_DEVICES)
    monkeypatch.setitem(sys.modules, "sounddevice", sd)
    monkeypatch.setattr(audio_backend, "_done", False)
    monkeypatch.setattr(audio_backend, "_chosen", None)
    monkeypatch.setattr(audio_backend, "_streams", audio_backend.weakref.WeakSet())
    return sd


def test_headphones_connected_after_the_start_are_listed_after_a_rescan(restartable):
    sd = restartable
    audio_backend.host_api()
    sd.plugged.append(BUDS)
    sd._apis = [*WINDOWS_APIS[:2], dict(WINDOWS_APIS[2], default_output_device=14), WINDOWS_APIS[3]]
    assert BUDS not in sd.query_devices()                       # PortAudio's list is the one from its start
    assert audio_backend.rescan()
    assert BUDS in audio_backend.devices_of_host_api(sd.query_devices())
    assert sd.default.device == (12, 14)                        # the new default output of WASAPI


def test_no_rescan_while_a_stream_is_open_because_restarting_portaudio_would_close_it(restartable):
    stream = audio_backend.opened(Stream())
    assert not audio_backend.rescan() and restartable.restarts == 0
    stream.closed = True
    assert audio_backend.rescan() and restartable.restarts == 1


def test_a_restart_that_fails_is_reported_and_the_next_rescan_brings_portaudio_back(restartable, monkeypatch):
    sd = restartable
    audio_backend.host_api()
    start = sd._initialize

    def broken():
        raise OSError("PortAudio cannot start")

    monkeypatch.setattr(sd, "_initialize", broken)
    assert not audio_backend.rescan()                          # stopped, could not start again
    assert sd._initialized == 0
    monkeypatch.setattr(sd, "_initialize", start)              # the next try (the list opened again) works
    sd.plugged.append(BUDS)
    assert audio_backend.rescan() and sd._initialized == 1     # started once, not stopped first
    assert BUDS in audio_backend.devices_of_host_api(sd.query_devices()) and sd.default.device == (12, 10)
