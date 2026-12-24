"""Playing events back: when each one is applied, and what a setting does.

No sound and no waiting: the fake ``pyo`` of ``conftest.py``, and a clock that moves
only when somebody sleeps.
"""

import pytest


@pytest.fixture
def played(fake_pyo_util, monkeypatch):
    """``make(**synth_kwargs) -> (synth, log)``; the log has (time, what happened)."""
    now, log = [100.0], []

    class Clock:
        @staticmethod
        def time():
            return now[0]

        @staticmethod
        def sleep(seconds):
            assert seconds >= 0
            now[0] += seconds

    monkeypatch.setattr(fake_pyo_util, "time", Clock)

    def note(what):
        log.append((round(now[0] - 100, 6), what))

    class Freq(fake_pyo_util.SigTo):
        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)
            if getattr(self, "is_ready", False) and name != "is_ready":
                note((name, value))

    def dict_to_sigto(spec):
        spec = spec if isinstance(spec, dict) else {"value": spec}
        sig = Freq(**spec)
        sig.is_ready = True
        return sig

    monkeypatch.setattr(fake_pyo_util, "dict_to_sigto", dict_to_sigto)

    class Output:
        def out(self):
            return self

        def stop(self):
            note("stop")

    def tone(freq=440, waveform="sine"):
        note(f"build {waveform}")
        return Output()

    def make(**kwargs):
        synth = fake_pyo_util.Synth(tone, dials="freq", settings="waveform", **kwargs)
        return synth, log

    return make


RECORDING = [
    (
        0,
        {"freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0}, "waveform": "sine"},
    ),
    (0.5, {"freq": 220}),
    (0.503, {"freq": 221}),
    (2.0, {"waveform": "square", "freq": 330}),
    (3.25, {}),
]


def _values(log):
    return [(t, what[1]) for t, what in log if what[0] == "value"]


def test_a_recording_is_replayed_at_its_own_pace(played):
    synth, log = played()
    synth.replay_events(RECORDING, tail_time=1)
    assert _values(log) == [(0, 440), (0.5, 220), (0.503, 221), (2.0, 330)]
    assert log[-1] == (4.25, "stop")


def test_a_setting_rebuilds_the_synth_when_it_changes(played):
    synth, log = played()
    synth.replay_events(RECORDING)
    builds = [(t, what) for t, what in log if str(what).startswith("build")]
    assert builds == [(0, "build sine"), (2.0, "build square")]
    assert synth.knobs["waveform"] == "square"


def test_what_was_played_was_recorded_and_plays_the_same_again(played):
    synth, log = played()
    synth.replay_events(RECORDING)
    first, again = _values(log), synth.get_recording()
    log.clear()
    replayed, log2 = played()
    replayed.replay_events(again)
    start = log2[0][0]
    values = [(round(t - start, 6), v) for t, v in _values(log2)]
    assert [v for v in values if v not in first[:1]] == first[1:]


def test_a_live_stream_is_played_as_it_comes(played):
    synth, log = played()

    def sensor():
        for freq in (100, None, None, 200):
            yield None if freq is None else {"freq": freq}
        # what came is already sounding while the stream goes on
        assert _values(log) == [(0, 100), (0.02, 200)]
        yield {"freq": 300}

    synth.play_events(sensor(), idle_sleep_time=0.01, tail_time=0)
    assert _values(log)[-1] == (0.02, 300)


def test_the_delay_is_between_events(played):
    synth, log = played()
    events = iter([{"freq": 1}, {"freq": 2}, {"freq": 3}])
    synth.play_events(events, inter_event_delay=0.5, tail_time=0)
    assert _values(log) == [(0, 1), (0.5, 2), (1.0, 3)]
    assert log[-1] == (1.0, "stop")


def test_values_are_translated_once_and_the_events_left_alone(played, capsys):
    synth, log = played(value_trans={"freq": lambda note: note * 10})
    events = [
        (0, {"freq": {"value": 6, "time": 1}}),
        (1, {"freq": 7}),
        (2, {"waveform": "saw"}),
    ]
    for _ in range(2):
        log.clear()
        synth.replay_events(events)
        assert [v for _, v in _values(log)] == [60, 70]
    assert events[0][1] == {"freq": {"value": 6, "time": 1}}
    assert capsys.readouterr().out == ""


def test_an_unknown_parameter_stops_the_synth(played):
    synth, log = played()
    with pytest.raises(ValueError, match="Unknown parameter"):
        synth.replay_events([(0, {"frequency": 1})])
    assert log[-1][1] == "stop"
