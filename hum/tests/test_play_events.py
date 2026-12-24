"""Playing events back: when each one is applied, and what a setting does.

No sound and no waiting: the fake ``pyo`` of ``conftest.py``, and a clock that moves
only when somebody sleeps.
"""

from fractions import Fraction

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

    def make(func=tone, *, settings="waveform", **kwargs):
        synth = fake_pyo_util.Synth(func, dials="freq", settings=settings, **kwargs)
        return synth, log

    make.output = Output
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


def test_a_rebuild_keeps_how_a_dial_moves(played):
    synth, _ = played()
    start = {
        "freq": {"value": 440, "time": 1, "mul": 0.5, "add": 3},
        "waveform": "sine",
    }
    glide = {"freq": {"value": 880, "time": 3}, "waveform": "saw"}
    seen = []

    def events():
        yield start
        yield {"waveform": "square"}
        seen.append(vars(synth.knobs["freq"]).copy())
        yield glide
        seen.append(vars(synth.knobs["freq"]).copy())

    synth.play_events(events())
    kept, gliding = [{k: d[k] for k in ("value", "time", "mul", "add")} for d in seen]
    assert kept == {"value": 440, "time": 1, "mul": 0.5, "add": 3}
    assert gliding == {"value": 880, "time": 3, "mul": 0.5, "add": 3}


def _dial(synth):
    return {k: getattr(synth.knobs["freq"], k) for k in ("init", "value", "time")}


def test_a_rebuilt_dial_moves_from_where_it_was(played):
    synth, _ = played()
    with synth:
        synth.update({"freq": {"value": 880, "time": 3}, "waveform": "saw"})
        assert _dial(synth) == {"init": 440, "value": 880, "time": 3}
        synth.update({"waveform": "square"})
        assert _dial(synth) == {"init": 880, "value": 880, "time": 3}


def test_a_start_after_a_rebuild_does_not_glide(played):
    synth, _ = played()
    with synth:
        synth.update({"freq": {"value": 880, "time": 3}, "waveform": "saw"})
    with synth:
        assert _dial(synth) == {"init": 0, "value": 880, "time": 0.025}
        assert synth.knobs["waveform"] == "saw"
    assert synth.get_recording()[0][1]["freq"]["time"] == 0.025


@pytest.mark.parametrize(
    "value, init, time",
    [(Fraction(880), 880, 3), ([880, 890], 0, 0.025)],
    ids=["a number that is not a float", "a list"],
)
def test_a_rebuilt_dial_never_glides_up_from_0(played, value, init, time):
    synth, _ = played()
    with synth:
        synth.update({"freq": {"value": value, "time": 3}})
        synth.update({"waveform": "saw"})
        assert _dial(synth) == {"init": init, "value": value, "time": time}


def test_a_translated_setting_replays_as_it_was(played):
    trans = {"waveform": lambda name: name + "!"}
    synth, log = played(value_trans=trans)
    with synth:
        synth.update({"waveform": "saw"})
    with synth:
        pass
    recording = synth.get_recording()
    log.clear()
    synth.replay_events(recording)
    assert [what for _, what in log if str(what).startswith("build")] == ["build saw!"]


def test_nothing_to_replay_is_said_before_the_synth_starts(played):
    synth, log = played()
    with pytest.raises(IndexError, match="Nothing to replay"):
        synth.replay_events([])
    assert log == []


def test_a_recording_holds_parameters_that_cannot_be_updated(played):
    def tone(freq=440, amp=0.5, waveform="sine"):
        return played.output()

    synth, log = played(tone)
    with synth:
        synth.update({"freq": 220})
    recording = synth.get_recording()
    assert "amp" in recording[0][1]
    log.clear()
    synth.replay_events(recording)
    assert 220 in [v for _, v in _values(log)]


def test_a_setting_that_holds_a_signal(played, fake_pyo_util):
    built = []

    def tone(freq=440, amp=0.5, waveform="sine"):
        built.append(amp)
        return played.output()

    synth, _ = played(tone, settings="amp waveform")
    signal = fake_pyo_util.SigTo(0.3, 2)
    with synth:
        synth.update({"amp": signal})
        assert built[-1] is signal
    with synth:
        pass
    n_built = len(built)
    synth.replay_events(synth.get_recording())
    assert len(built) == n_built + 1  # started, and not built again
    with synth:
        synth.update({"waveform": "saw"})
        assert built[-1] == 0.3
        synth.update({"amp": signal})
        synth.update({"amp": 0.7})
        assert built[-1] == 0.7


def test_a_setting_that_was_deleted_can_be_set_again(played):
    synth, log = played()
    with synth:
        del synth.knobs["waveform"]
        synth.update({"waveform": "saw"})
    assert (0, "build saw") in log


class _Array:
    """As a numpy array: comparing gives one answer per element, not a bool."""

    def __eq__(self, other):
        return _Array()

    def __bool__(self):
        raise ValueError("ambiguous")


def test_a_setting_that_does_not_compare_to_a_bool(played):
    def tone(freq=440, waveform=_Array()):
        return played.output()

    synth, log = played(tone)
    synth.replay_events([(0, {"waveform": _Array(), "freq": 1})])
    synth.replay_events([(0, {"waveform": synth.knobs["waveform"], "freq": 2})])
    synth.replay_events([(0, {"waveform": [_Array()], "freq": 3})])
    synth.replay_events([(0, {"waveform": [_Array()], "freq": 4})])
    assert [v for _, v in _values(log)] == [1, 2, 3, 4]


def test_a_setting_that_is_a_dict_is_translated_whole(played):
    built = []

    def tone(freq=440, waveform=None):
        built.append(waveform)
        return played.output()

    synth, _ = played(
        tone, value_trans={"waveform": lambda w: w and {"value": w["value"] * 10}}
    )
    with synth:
        synth.update({"waveform": {"value": 2}})
    assert built[-1] == {"value": 20}


def test_pairs_keep_their_times_and_their_list_may_be_the_log(played):
    log_list = [(0, {"freq": 1}), (0.003, {"freq": 2}), (1.003, {"freq": 3})]
    synth, log = played(event_log_factory=lambda: log_list)
    synth.play_events(log_list, idle_sleep_time=0.02)
    assert _values(log) == [(0, 1), (0.003, 2), (1.003, 3)]
    log.clear()
    synth.replay_events(log_list[:3])
    assert [v for _, v in _values(log)] == [1, 2, 3]
