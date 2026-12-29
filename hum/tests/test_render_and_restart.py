"""What a render leaves on the disk, and what a synth starts again with.

No sound: the fake ``pyo`` of ``conftest.py``.
"""

import os

import pytest

EVENTS = [(0, {"freq": 440}), (1, {"freq": 220}), (2, {})]


class Output:
    def out(self):
        return self

    def stop(self):
        pass


@pytest.fixture
def synth(fake_pyo_util):
    def tone(freq=440, amp=0.5, waveform="sine"):
        return Output()

    return fake_pyo_util.Synth(tone, dials="freq amp", settings="waveform")


# --- the file of a render -------------------------------------------------------------


@pytest.fixture
def temp_files(tmp_path, monkeypatch):
    """``temp_files()`` lists what is in the temporary folder."""
    folder = tmp_path / "temp"
    folder.mkdir()
    monkeypatch.setattr("tempfile.tempdir", str(folder))
    return lambda: sorted(folder.iterdir())


def test_a_render_that_returns_bytes_leaves_no_file(synth, temp_files):
    assert synth.render_events(EVENTS) == b"fake-audio"
    assert synth.render_events(EVENTS, egress=len) == len(b"fake-audio")
    assert temp_files() == []


def test_a_render_that_fails_leaves_no_file(synth, temp_files, fake_pyo_util):
    with pytest.raises(ValueError, match="Invalid egress"):
        synth.render_events(EVENTS, egress="not a function")

    def save(self, path):
        raise OSError("no space")

    fake_pyo_util.NewTable.save = save
    for egress in (len, None):
        with pytest.raises(OSError, match="no space"):
            synth.render_events(EVENTS, egress=egress)
    assert temp_files() == []


def test_a_render_that_returns_its_path_keeps_the_file(synth, temp_files):
    path = synth.render_events(EVENTS, egress=None)
    assert [str(p) for p in temp_files()] == [path]


@pytest.mark.parametrize("egress", [None, len])
def test_a_file_that_was_asked_for_is_kept(synth, tmp_path, egress):
    path = tmp_path / "out.wav"
    synth.render_events(EVENTS, output_filepath=str(path), egress=egress)
    assert path.read_bytes() == b"fake-audio"


def test_a_file_that_cannot_be_removed_does_not_cost_the_audio(
    synth, temp_files, monkeypatch
):
    def unlink(path, **kwargs):
        raise PermissionError(path)

    monkeypatch.setattr(os, "unlink", unlink)
    assert synth.render_events(EVENTS) == b"fake-audio"


# --- what a synth starts again with ---------------------------------------------------


def _dial(synth, name="freq"):
    return {k: getattr(synth.knobs[name], k) for k in ("value", "time", "mul", "add")}


def test_a_dial_keeps_its_value_when_the_synth_starts_again(synth):
    with synth:
        synth(freq=660)
    with synth:
        assert _dial(synth) == {"value": 660, "time": 0.025, "mul": 1, "add": 0}
        assert _dial(synth, "amp")["value"] == 0.5
    assert synth.get_recording()[0][1]["freq"]["value"] == 660


@pytest.mark.parametrize("rebuild", [False, True])
def test_a_dial_keeps_mul_and_add_but_does_not_glide_up_at_the_start(synth, rebuild):
    with synth:
        synth(freq={"value": 880, "time": 3, "mul": 0.5, "add": 3})
        if rebuild:
            synth(waveform="saw")
    with synth:
        assert _dial(synth) == {"value": 880, "time": 0.025, "mul": 0.5, "add": 3}


def test_a_dial_starts_in_the_time_that_the_synth_function_gives_it(fake_pyo_util):
    def tone(freq={"value": 440, "time": 1, "init": 440}, amp=0.5):
        return Output()

    synth = fake_pyo_util.Synth(tone, dials="freq amp")
    with synth:
        synth(freq={"value": 220, "time": 3})
    with synth:
        assert _dial(synth) == {"value": 220, "time": 1, "mul": 1, "add": 0}
        assert synth.knobs["freq"].init == 440


def test_a_dial_moved_through_the_knobs_is_kept_too(synth):
    with synth:
        synth.knobs.update({"freq": 660})
    with synth:
        assert _dial(synth)["value"] == 660


def test_a_dial_set_before_the_first_start(synth):
    synth(freq={"value": 660, "time": 2})
    with synth:
        assert _dial(synth) == {"value": 660, "time": 2, "mul": 1, "add": 0}


def test_a_dial_taken_from_the_knobs_starts_where_the_last_rebuild_had_it(synth):
    with synth:
        synth(freq=660)
        synth(waveform="saw")
        del synth.knobs["freq"]
    with synth:
        assert _dial(synth)["value"] == 660


def test_a_parameter_that_is_no_dial_or_setting_is_kept_by_a_rebuild(fake_pyo_util):
    def tone(freq=440, amp=0.5, waveform="sine"):
        return Output()

    synth = fake_pyo_util.Synth(tone, dials="freq", settings="waveform")
    with synth:
        synth.knobs.update({"amp": 0.1})
        synth(waveform="saw")
    with synth:
        assert (synth.knobs["amp"], synth.knobs["waveform"]) == (0.1, "saw")


def test_a_replay_starts_from_the_last_state_and_a_recording_names_it_all(synth):
    with synth:
        synth(freq={"value": 220, "mul": 2})
    recording = [(0, {"freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0}})]
    synth.replay_events(recording, tail_time=0)
    assert _dial(synth) == recording[0][1]["freq"]
    synth.replay_events([(0, {"amp": 0.1})], tail_time=0)
    assert _dial(synth)["value"] == 440
    assert _dial(synth, "amp")["value"] == 0.1


def test_a_value_is_translated_once_over_many_starts(fake_pyo_util):
    def tone(freq=440):
        return Output()

    synth = fake_pyo_util.Synth(
        tone, dials="freq", value_trans={"freq": lambda note: note * 10}
    )
    with synth:
        synth(freq=6)
    for _ in range(2):
        with synth:
            assert _dial(synth)["value"] == 60
