> built 2026-12-29 21:12 UTC from e3effc0 (master) · hum 1.0.17. Details: build_info.json

# index.html.md

# hum

A Python synthesizer for creating and manipulating audio signals: play a sound, change its knobs while it plays, record every change, and replay or render the recording to an audio file.

```bash
pip install hum
```

Some functionality depends on [pyo](https://belangeo.github.io/pyo/download.html), which itself requires some tools (namely [portaudio](https://www.portaudio.com/) and [Portmidi](https://github.com/PortMidi/portmidi)) that *may* have to be installed manually. The examples below need pyo and an audio output device.

## Overview

The `Synth` class is a powerful wrapper around Pyo’s audio engine, providing:

1. **Real-time parameter control** - Change audio parameters (knobs) during playback
2. **Event recording** - Automatically record all parameter changes with timestamps
3. **Event playback** - Replay recorded events exactly as they happened
4. **Event rendering** - Convert recorded events into audio files
5. **Context manager** - Clean resource management with `with` statements

## Getting Started with Synth

```python
from hum.pyo_util import Synth
```

## Simple Synth Test

Let’s start with a simple sine wave synthesizer that demonstrates the basic functionality:

```python
import time
from pyo import Sine
import recode
from hum.pyo_util import Synth, DFLT_PYO_SR, round_event_times
from hum.extra_util import estimate_frequencies

base_freq = 220


# Make a synth that plays a simple sine wave
def simple_sine(freq=base_freq):
    return Sine(freq=freq)


s = Synth(simple_sine)

# Define a sequence of frequencies to play
freq_sequence = [base_freq] + [base_freq * 3 / 2, base_freq * 2]

# Play the frequencies in sequence
with s:
    time.sleep(1)  # let base_freq play for a second
    s(freq=freq_sequence[1])  # Change to 330 Hz
    time.sleep(1)  # play that for a second
    s["freq"] = freq_sequence[2]  # Change to 440 Hz (alternative syntax)
    time.sleep(1)  # play that for a second
    # The context manager exits here, which stops the synth
```

After playing the synth, you can retrieve the recorded events:

```python
# Get the recorded events
events = s.get_recording()

# Round timestamps for better readability
events = list(round_event_times(events, round_to=0.1))

# These are the events we expect to see:
expected_events = [
    (
        0.0,
        {
            # First event contains the synth's initial parameters
            "freq": {"value": 220, "time": 0.025, "mul": 1, "add": 0},
        },
    ),
    (1.0, {"freq": 330.0}),  # Second event at 1.0 seconds
    (2.0, {"freq": 440}),  # Third event at 2.0 seconds
    (3.0, {}),  # Final event marks the end of recording
]

# Verify that we got what we expected
assert events == expected_events
```

You can render these events to audio:

```python
# Render events to WAV format bytes
wav_bytes = s.render_events(events)

# Decode and verify the WAV bytes
wf, sr = recode.decode_wav_bytes(wav_bytes)
assert sr == DFLT_PYO_SR
total_duration = len(wf) / sr
assert abs(total_duration - 3.0) < 0.1
```

This simple example demonstrates the core functionality of the `Synth` class:

- Creating a synthesizer with a function that returns a Pyo object
- Playing the synth with real-time parameter changes
- Recording parameter changes as events
- Rendering events to audio

## Interactive Usage in a REPL

For more interactive work, you can use the `Synth` class in a REPL environment. This allows you to experiment with different parameters in real-time.

### Parameter Types: Dials vs Settings

The `Synth` class distinguishes between two types of parameters:

1. **Dials** - Real-time controllable parameters that use `pyo.SigTo` for smooth transitions
2. **Settings** - Parameters that require rebuilding the synthesis graph when changed

By default, all parameters are treated as dials. You can specify which parameters should be dials or settings using the decorator syntax:

```python
from pyo import LFO, Adsr, Sine
from hum.pyo_util import Synth
from time import sleep


# Note that here we explicitly tell Synth what arguments are "dials" and what are "settings"
@Synth(dials="freq", settings="waveform attack")
def simple_waveform_synth(freq=440, attack=0.01, waveform="sine"):
    env = Adsr(
        attack=attack, decay=0.1, sustain=0.8, release=0.1, dur=0, mul=0.5
    ).play()
    wave = {
        "sine": Sine,
        "triangle": lambda freq, mul: LFO(freq=freq, type=3, mul=mul),
        "square": lambda freq, mul: LFO(freq=freq, type=1, mul=mul),
    }.get(waveform, Sine)
    return wave(freq=freq, mul=env)
```

In this example:

- `freq` is a dial - It changes smoothly in real-time
- `waveform` and `attack` are settings - Changing them rebuilds the synth

### Interactive Control

For interactive control in a REPL, you need to explicitly start and stop the synth:

```python
# Start the synth (begins making sound)
simple_waveform_synth.start()

# Change the frequency
simple_waveform_synth(freq=440 * 3 / 2)  # Change to 660 Hz
# The sound continues to play, but now at a different frequency

# Change multiple parameters at once
simple_waveform_synth(freq=440, waveform="triangle")
# Now playing a triangle wave at 440 Hz

# Change the waveform and attack time
simple_waveform_synth(waveform="square", attack=0.5)
# Note: You won't hear the change in attack time until the next note is played!

# Stop the synth when done
simple_waveform_synth.stop()
```

Note that when you restart a synth, it retains its last state:

```python
# Start the synth again - it will use the last parameter values
simple_waveform_synth.start()  # Still has square waveform and attack=0.5

# Change back to sine wave
simple_waveform_synth(waveform="sine")  # Note the attack is still 0.5

# Stop the synth when done
simple_waveform_synth.stop()
```

> **Warning**: Always remember to stop your synths when done to avoid resource issues. Using the context manager approach is recommended for automatic cleanup.

## Precomputed Knob Changes

Instead of interactive control, you can also precompute a sequence of parameter changes:

```python
from pyo import LFO, Adsr, Sine
from hum.pyo_util import Synth
from time import sleep


@Synth(dials="freq", settings="waveform attack")
def simple_waveform_synth(freq=440, attack=0.01, waveform="sine"):
    env = Adsr(
        attack=attack, decay=0.1, sustain=0.8, release=0.1, dur=0, mul=0.5
    ).play()
    wave = {
        "sine": Sine,
        "triangle": lambda freq, mul: LFO(freq=freq, type=3, mul=mul),
        "square": lambda freq, mul: LFO(freq=freq, type=1, mul=mul),
    }.get(waveform, Sine)
    return wave(freq=freq, mul=env)


with simple_waveform_synth as s:
    sleep(1)  # Play default settings for a second
    s(freq=440 * 3 / 2)  # Change to 660 Hz
    sleep(1)
    s(freq=440, waveform="triangle")  # Change to triangle wave at 440 Hz
    sleep(0.5)  # Shorter wait this time
    s(waveform="square", attack=0.5)  # Change to square wave with longer attack
    sleep(2)  # Wait a bit longer
    s(waveform="sine")  # Change back to sine wave (attack still 0.5)
    sleep(1)  # Wait for the final change to be heard
```

## Recording and Analyzing Events

The `Synth` class automatically records all parameter changes with timestamps:

```python
# Get the recorded events after playing
events = simple_waveform_synth.get_recording()
```

This gives you a list of timestamped parameter changes:

```python
[
    (
        0,
        {
            "freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0},
            "attack": 0.01,
            "waveform": "sine",
        },
    ),
    (1.0052499771118164, {"freq": 660.0}),
    (2.007974863052368, {"freq": 440, "waveform": "triangle"}),
    (2.0084967613220215, {"waveform": "triangle"}),
    (2.515920877456665, {"waveform": "square", "attack": 0.5}),
    (2.518988609313965, {"waveform": "square", "attack": 0.5}),
    (4.524500846862793, {"waveform": "sine"}),
    (4.525563716888428, {"waveform": "sine"}),
    (5.528840780258179, {}),
]
```

You can round the timestamps for better readability:

```python
from hum.pyo_util import round_event_times

events = list(round_event_times(simple_waveform_synth.get_recording(), 0.1))
```

This gives you a cleaner view:

```python
[
    (
        0.0,
        {
            "freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0},
            "attack": 0.01,
            "waveform": "sine",
        },
    ),
    (1.0, {"freq": 660.0}),
    (2.0, {"freq": 440, "waveform": "triangle"}),
    (2.0, {"waveform": "triangle"}),
    (2.5, {"waveform": "square", "attack": 0.5}),
    (2.5, {"waveform": "square", "attack": 0.5}),
    (4.5, {"waveform": "sine"}),
    (4.5, {"waveform": "sine"}),
    (5.5, {}),
]
```

## Composing with Event Sequences

You can create, edit, or manipulate event sequences directly:

```python
# Manually define an event sequence
events = [
    (
        0.0,
        {
            "freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0},
            "attack": 0.01,
            "waveform": "sine",
        },
    ),
    (1.0, {"freq": 660.0}),
    (2.0, {"freq": 440, "waveform": "triangle"}),
    (2.0, {"waveform": "triangle"}),
    (2.5, {"waveform": "square", "attack": 0.5}),
    (2.5, {"waveform": "square", "attack": 0.5}),
    (4.5, {"waveform": "sine"}),
    (4.5, {"waveform": "sine"}),
    (5.5, {}),
]
```

### Replaying Events

You can replay any event sequence through a compatible synth:

```python
@Synth(dials="freq", settings="waveform attack")
def simple_waveform_synth(freq=440, attack=0.01, waveform="sine"):
    env = Adsr(
        attack=attack, decay=0.1, sustain=0.8, release=0.1, dur=0, mul=0.5
    ).play()
    wave = {
        "sine": Sine,
        "triangle": lambda freq, mul: LFO(freq=freq, type=3, mul=mul),
        "square": lambda freq, mul: LFO(freq=freq, type=1, mul=mul),
    }.get(waveform, Sine)
    return wave(freq=freq, mul=env)


# Replay the event sequence
simple_waveform_synth.replay_events(events)
```

### Rendering Events to Audio

You can render events to audio without real-time playback:

```python
import recode

# Render events to WAV format bytes
wav_bytes = simple_waveform_synth.render_events(events)

# Decode the WAV bytes for analysis or saving
wf, sr = recode.decode_wav_bytes(wav_bytes)

# Visualize the waveform
from hum import disp_wf

disp_wf(wf, sr)
```

## Advanced Features

### ReplayEvents Class

The `ReplayEvents` class is a utility for replaying timestamped events with proper timing:

```python
from hum.pyo_util import ReplayEvents

# Get your events, either from a recording or created manually
events = [
    (0.0, {"freq": {"value": 440, "time": 0.025, "mul": 1, "add": 0}}),
    (1.0, {"freq": 330.0}),
    (2.0, {"freq": 440}),
    (3.0, {}),
]

# Create a replay generator and iterate through it
for knob_update in ReplayEvents(events):
    print(f"Update: {knob_update}")
    # Do something with each update
```

The `ReplayEvents` class supports options like:

- `emit_none`: If True, yields None to simulate time passing
- `time_scale`: Speed up or slow down playback (e.g., 2.0 for twice as fast)
- `ensure_sorted`: Sort events by timestamp before playback

### Event Manipulation and Composition

You can manipulate event sequences programmatically:

```python
# Create a modified version by changing timestamps
faster_events = [(t / 2, params) for t, params in events]

# Create a reversed sequence
reversed_events = [(events[-1][0] - t, params) for t, params in events]

# Combine sequences by appending
melody = events + [(t + events[-1][0], params) for t, params in events]


# Transpose a sequence by modifying frequency values
def transpose(events, semitones):
    factor = 2 ** (semitones / 12)
    result = []
    for t, params in events:
        new_params = params.copy()
        if "freq" in new_params:
            if isinstance(new_params["freq"], dict):
                new_params["freq"] = {
                    k: v * factor if k == "value" else v
                    for k, v in new_params["freq"].items()
                }
            else:
                new_params["freq"] = new_params["freq"] * factor
        result.append((t, new_params))
    return result


# Transpose up a perfect fifth (7 semitones)
fifth_up = transpose(events, 7)
```

### Complex Synthesis Graphs

You can create more sophisticated synthesis graphs by combining Pyo objects:

```python
from pyo import Sine, Delay, Chorus, Harmonizer, MoogLP


@Synth(dials="freq cutoff", settings="delay_time num_voices")
def complex_synth(freq=440, cutoff=2000, delay_time=0.25, num_voices=3):
    # Create a sine oscillator
    osc = Sine(freq=freq, mul=0.3)

    # Add harmonizer for multiple voices
    harm = Harmonizer(osc, transpo=[0, 7, 12][:num_voices], feedback=0.1)

    # Add a filter
    filt = MoogLP(harm, freq=cutoff, res=0.3)

    # etc...
```

## Hooking a Synth to Event Streams

You can connect your synths to external event sources like keyboards, sensors, or algorithmic generators. This allows you to create interactive instruments or audio installations.

### Keyboard Control Integration

The `keyboard_control.py` module provides a way to connect keyboard events to your synths, creating an interactive musical instrument controlled by your computer keyboard.

The module works by:

1. Detecting keyboard events using the `pynput` library
2. Mapping keys to synth parameters using a configurable dictionary
3. Calling your synth function with the mapped parameters when keys are pressed
4. Supporting multiple callback patterns and configuration options

### Command Line Usage

The simplest way to try keyboard control is through the command line:

```bash
python -m hum.examples.keyboard_control \
  --callback "hum.pyo_synths:sine" \
  --arg-mapping '{"q":130.81,"w":146.83,"e":164.81,"r":174.61,"t":196.00,"y":220.00,"u":246.94,"i":261.63,"o":293.66,"p":329.63,"a":261.63,"s":293.66,"d":329.63,"f":349.23,"g":392.00,"h":440.00,"j":493.88,"k":523.25,"l":587.33,"z":523.25,"x":587.33,"c":659.25,"v":698.46,"b":783.99,"n":880.00,"m":987.77}' \
  --debug
```

This creates a two-octave piano keyboard layout on your QWERTY keyboard, where:

- The top two rows (Q-P and A-L) form the white keys
- The bottom row (Z-M) forms the black keys
- Each key is mapped to a specific frequency in Hz

### Programmatic Usage

You can also use the keyboard control module in your own code:

```python
from hum.examples.keyboard_control import keyboard_reader
from hum.pyo_synths import sine  # A pre-defined sine wave synth

# Define a mapping from keys to frequencies
key_mapping = {
    "a": 261.63,  # C4
    "s": 293.66,  # D4
    "d": 329.63,  # E4
    "f": 349.23,  # F4
    "g": 392.00,  # G4
    "h": 440.00,  # A4
    "j": 493.88,  # B4
    "k": 523.25,  # C5
}

# Create a keyboard reader with the mapping
reader = keyboard_reader(
    callback=sine, arg_mapping=key_mapping, exit_key="escape", read_rate=0.1, debug=True
)

# Process keyboard events
for event in reader:
    if event:
        print(f"Key pressed: {event['key']}")
    if event and event["key"] == "escape":
        break
```

### Advanced Mapping

You can map keys to complex parameter dictionaries for more control:

```python
# Map keys to multiple parameters
advanced_mapping = {
    "a": {"freq": 261.63, "waveform": "sine"},
    "s": {"freq": 293.66, "waveform": "triangle"},
    "d": {"freq": 329.63, "waveform": "square", "attack": 0.2},
}

# Use with a more complex synth
reader = keyboard_reader(callback=simple_waveform_synth, arg_mapping=advanced_mapping)
```

### How It Works Under the Hood

The `keyboard_control.py` module:

1. Registers a callback function with the `pynput` library to capture key presses
2. Processes the raw key data into a standardized format
3. Looks up the key in the mapping dictionary to find associated parameters
4. Calls the synth callback in the appropriate way based on its type:
   - If it’s a `Synth` instance, uses the `update` method
   - If it’s a regular function, calls it with the mapped parameters
5. Yields events in a generator pattern for processing in your code

This flexible design allows you to use keyboard control with any type of synth function or parameter mapping, making it easy to create interactive audio experiences.

## Use Cases

The `Synth` and keyboard control tools can be used for:

1. **Interactive Music Creation** - Build synthesizers and play them with your keyboard
2. **Sound Design** - Experiment with different parameters in real-time
3. **Education** - Demonstrate audio concepts with interactive examples
4. **Algorithmic Composition** - Create and manipulate event sequences programmatically
5. **Audio Prototyping** - Quickly test audio ideas before implementing them in other systems
6. **Game Audio** - Create dynamic sound effects that respond to game events
7. **Installation Art** - Build interactive audio installations
8. **Live Performance** - Control audio in real-time for live shows

## Tips and Best Practices

1. **Use Context Managers** - The `with` statement ensures proper cleanup
2. **Round Timestamps** - Use `round_event_times` for readable event sequences
3. **Resource Management** - Always stop synths when done to free audio resources
4. **Separate Concerns** - Use dials for real-time control and settings for structural changes
5. **Start Simple** - Build up complexity gradually as you get comfortable with the system
6. **Use Generators** - The functional approach to audio processing is powerful and flexible
7. **Test with Rendering** - Use `render_events` to test your sequences without real-time playback
8. **Documentation** - Document your synth functions with docstrings and examples

## Under the Hood

The `Synth` class works by:

1. Converting parameters to Pyo’s `SigTo` objects for smooth transitions
2. Managing a Pyo server for audio processing
3. Recording all parameter changes with timestamps
4. Managing the underlying synthesis graph rebuilding when necessary
5. Handling event serialization and deserialization

The `keyboard_control` module:

1. Uses non-blocking event detection to capture keystrokes
2. Processes key events into a consistent format
3. Maps keys to synth parameters using configurable dictionaries
4. Handles different types of callback functions adaptively


# api.html.md

# API reference

| [`hum`](_autosummary/hum.html.md#module-hum)   | Tools to create and manipulate audio.   |
|-------------------------------------------------------------------|-----------------------------------------|


# _autosummary/hum.html.md

# hum

Tools to create and manipulate audio.

`import hum` and the plotting/chunking utilities work with no audio engine
installed. The synthesis features (`Synth` and the `hum.pyo_util` /
`hum.pyo_synths` / `hum.synth_funcs` modules) require the optional `pyo`
audio engine — install it with `pip install hum[audio]` (pyo itself needs the
system libraries portaudio and portmidi). `Synth` is exposed lazily here, so
it is only imported (and only requires pyo) when you actually use it.

### Modules

| [`event_params`](_autosummary/hum.event_params.html.md#module-hum.event_params)   | Partition a recorded control-event stream into dials and settings.   |
|-----------------------------------------------------------------------------------------|----------------------------------------------------------------------|
| [`extra_util`](_autosummary/hum.extra_util.html.md#module-hum.extra_util)       | Extra utils that require more dependencies                           |
| [`util`](_autosummary/hum.util.html.md#module-hum.util)                   | A few general utils                                                  |
| [`utils`](_autosummary/hum.utils.html.md#module-hum.utils)                 | General utils                                                        |


# _autosummary/hum.event_params.html.md

# hum.event_params

Partition a recorded control-event stream into dials and settings.

A `Synth` records *every* parameter it knows about: its first recorded event is
a full snapshot of the initial state, so a recording always mentions the
*settings* (structural, non-live parameters such as a waveform name) alongside
the *dials* (live, continuously-controllable parameters such as a frequency).

When such a recording is rendered offline, only the dials may be driven by a
control signal. Wrapping a setting in one hands the synth function a signal
object where it expected a plain value – a synth that uses a setting as a dict
key then fails with `TypeError: unhashable type`, and one that merely compares
it misbehaves silently.

[`plan_render_params()`](_autosummary/hum.event_params.html.md#hum.event_params.plan_render_params) computes that split. It is deliberately free of any
`pyo` import so the rule can be reasoned about – and tested – without the
optional audio engine installed.

### Functions

| [`plan_render_params`](_autosummary/hum.event_params.html.md#hum.event_params.plan_render_params)(control_events, \*, dials, ...)   | Split a recorded control-event stream into dials to drive and settings to bake.   |
|-------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|

### Classes

| [`RenderParamPlan`](_autosummary/hum.event_params.html.md#hum.event_params.RenderParamPlan)(dial_keys, settings_values, ...)   | How a recorded control-event stream maps onto a single render graph.   |
|-----------------------------------------------------------------------------------------------------|------------------------------------------------------------------------|

### Exceptions

| [`RenderParamWarning`](_autosummary/hum.event_params.html.md#hum.event_params.RenderParamWarning)   | Raised (as a warning) when a recorded event cannot be honored on render.   |
|-----------------------------------------------------------------------|----------------------------------------------------------------------------|

### *class* hum.event_params.RenderParamPlan(dial_keys, settings_values, dial_events, ignored_settings_changes, unknown_keys)

Bases: [`NamedTuple`](https://docs.python.org/3/library/typing.html#typing.NamedTuple)

How a recorded control-event stream maps onto a single render graph.

#### dial_keys

The dials actually mentioned by the recording. These – and only these –
get a live control signal.

* **Type:**
  [*frozenset*](https://docs.python.org/3/builtins/stdtypes.html#frozenset) of [*str*](https://docs.python.org/3/builtins/stdtypes.html#str)

#### settings_values

Settings values baked into the graph at build time.

* **Type:**
  [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict)

#### dial_events

The event stream with every non-dial key removed. Timestamps and event
count are preserved (an event may become empty), so render timing is
unaffected by the filtering.

* **Type:**
  [*list*](https://docs.python.org/3/builtins/stdtypes.html#list) of ([*float*](https://docs.python.org/3/builtins/functions.html#float), [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict))

#### ignored_settings_changes

Settings changes that appeared *after* the initial snapshot and were
dropped. A single offline graph cannot express the rebuild they need.

* **Type:**
  [*list*](https://docs.python.org/3/builtins/stdtypes.html#list) of ([*float*](https://docs.python.org/3/builtins/functions.html#float), [*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict))

#### unknown_keys

Recorded keys that are neither a dial nor a setting; also dropped.

* **Type:**
  [*frozenset*](https://docs.python.org/3/builtins/stdtypes.html#frozenset) of [*str*](https://docs.python.org/3/builtins/stdtypes.html#str)

#### dial_events *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[float](https://docs.python.org/3/builtins/functions.html#float), [Dict](https://docs.python.org/3/library/typing.html#typing.Dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)]]]*

Alias for field number 2

#### dial_keys *: [FrozenSet](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]*

Alias for field number 0

#### ignored_settings_changes *: [List](https://docs.python.org/3/library/typing.html#typing.List)[[Tuple](https://docs.python.org/3/library/typing.html#typing.Tuple)[[float](https://docs.python.org/3/builtins/functions.html#float), [Dict](https://docs.python.org/3/library/typing.html#typing.Dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)]]]*

Alias for field number 3

#### settings_values *: [Dict](https://docs.python.org/3/library/typing.html#typing.Dict)[[str](https://docs.python.org/3/builtins/stdtypes.html#str), [Any](https://docs.python.org/3/library/typing.html#typing.Any)]*

Alias for field number 1

#### unknown_keys *: [FrozenSet](https://docs.python.org/3/library/typing.html#typing.FrozenSet)[[str](https://docs.python.org/3/builtins/stdtypes.html#str)]*

Alias for field number 4

### *exception* hum.event_params.RenderParamWarning

Bases: [`UserWarning`](https://docs.python.org/3/builtins/exceptions.html#UserWarning)

Raised (as a warning) when a recorded event cannot be honored on render.

### hum.event_params.plan_render_params(control_events, `*`, dials, settings, settings_defaults=None, warn_on_ignored=True)

Split a recorded control-event stream into dials to drive and settings to bake.

Settings are taken from the recording’s *initial snapshot* (its first event),
falling back to `settings_defaults` for any setting the recording never
mentions. Settings changes later in the stream are dropped with a warning:
honoring one would require rebuilding the synthesis graph mid-render, which a
single offline render cannot express. (This mirrors the live path, where such
a change rebuilds the graph.)

* **Parameters:**
  * **control_events** ([`Sequence`](https://docs.python.org/3/library/typing.html#typing.Sequence)[[`Tuple`](https://docs.python.org/3/library/typing.html#typing.Tuple)[[`float`](https://docs.python.org/3/builtins/functions.html#float), [`Dict`](https://docs.python.org/3/library/typing.html#typing.Dict)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]]]) – The recorded stream, oldest first.
  * **dials** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Names of the live parameters.
  * **settings** ([`Iterable`](https://docs.python.org/3/library/typing.html#typing.Iterable)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)]) – Names of the structural parameters.
  * **settings_defaults** ([`Mapping`](https://docs.python.org/3/library/typing.html#typing.Mapping)[[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), [`Any`](https://docs.python.org/3/library/typing.html#typing.Any)]) – Fallback values for settings absent from the recording – typically the
    synth function’s own parameter defaults.
  * **warn_on_ignored** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – Whether to emit [`RenderParamWarning`](_autosummary/hum.event_params.html.md#hum.event_params.RenderParamWarning) for dropped keys.
* **Return type:**
  [`RenderParamPlan`](_autosummary/hum.event_params.html.md#hum.event_params.RenderParamPlan)

### Examples

A recording of one dial (`freq`) and one setting (`waveform`). The
setting is baked from the initial snapshot, never wrapped as a dial:

```pycon
>>> events = [(0.0, {'freq': 440, 'waveform': 'sine'}), (1.0, {'freq': 660})]
>>> plan = plan_render_params(events, dials={'freq'}, settings={'waveform'})
>>> sorted(plan.dial_keys)
['freq']
>>> plan.settings_values
{'waveform': 'sine'}
>>> plan.dial_events
[(0.0, {'freq': 440}), (1.0, {'freq': 660})]
```

A setting the recording never mentions falls back to its default:

```pycon
>>> plan = plan_render_params(
...     [(0.0, {'freq': 440})],
...     dials={'freq'},
...     settings={'waveform'},
...     settings_defaults={'freq': 440, 'waveform': 'sine'},
... )
>>> plan.settings_values
{'waveform': 'sine'}
```

A settings change *after* the initial snapshot is dropped (with a warning),
and the event keeps its slot so the render timing does not shift:

```pycon
>>> import warnings
>>> with warnings.catch_warnings(record=True) as caught:
...     warnings.simplefilter('always')
...     plan = plan_render_params(
...         [(0.0, {'freq': 440, 'waveform': 'sine'}), (1.0, {'waveform': 'square'})],
...         dials={'freq'},
...         settings={'waveform'},
...     )
>>> plan.settings_values
{'waveform': 'sine'}
>>> plan.dial_events
[(0.0, {'freq': 440}), (1.0, {})]
>>> plan.ignored_settings_changes
[(1.0, {'waveform': 'square'})]
>>> len(caught), issubclass(caught[0].category, RenderParamWarning)
(1, True)
```


# _autosummary/hum.extra_util.html.md

# hum.extra_util

Extra utils that require more dependencies

### Functions

| `estimate_chunk_frequency`(chk, sr)     |    |
|-----------------------------------------|----|
| `estimate_frequencies`(wf, sr, chunker) |    |


# _autosummary/hum.util.html.md

# hum.util

A few general utils

### Functions

| [`getmodulename`](_autosummary/hum.util.html.md#hum.util.getmodulename)(obj[, default])                    | Get name of module of object                                                           |
|---------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------|
| [`return_none`](_autosummary/hum.util.html.md#hum.util.return_none)(\*args, \*\*kwargs)                  | Return None for any arguments.                                                         |
| [`round_number`](_autosummary/hum.util.html.md#hum.util.round_number)(number[, round_to])                 | Round a number to the nearest multiple of round_to.                                    |
| [`round_numbers`](_autosummary/hum.util.html.md#hum.util.round_numbers)(items[, round_to, ...])            | Round numbers in an iterable, optionally extracting the number to round from an index. |
| [`scale_frequencies`](_autosummary/hum.util.html.md#hum.util.scale_frequencies)([scale, tuning, octave_range]) | Get frequencies for a given scale.                                                     |
| [`scale_snapper`](_autosummary/hum.util.html.md#hum.util.scale_snapper)([scale, tuning, octave_range])     | Snap frequency to the nearest midi note of the midi_nodes list, modulo 12.             |
| [`simple_chunker`](_autosummary/hum.util.html.md#hum.util.simple_chunker)(a, chk_size, \*[, include_tail])  | Chunks an iterable into non-overlapping chunks of size `chk_size`.                     |
| [`tempered_semitone_frequencies`](_autosummary/hum.util.html.md#hum.util.tempered_semitone_frequencies)([tuning, ...])     | Get a sorted list of frequencies for a given tuning and octave range.                  |

### Classes

| [`ListSnapper`](_autosummary/hum.util.html.md#hum.util.ListSnapper)(snap_values)       | Snap to the nearest value in a list.                    |
|---------------------------------------------------------------------------------|---------------------------------------------------------|
| `ModuleNotFoundErrorNiceMessage`([msg])                                         |                                                         |
| `ModuleNotFoundIgnore`()                                                        |                                                         |
| [`SnapToChromatic`](_autosummary/hum.util.html.md#hum.util.SnapToChromatic)([base_tuning]) | Snap to the nearest chromatic note in a tempered scale. |

### *class* hum.util.ListSnapper(snap_values)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Snap to the nearest value in a list.

```pycon
>>> snapper = ListSnapper([0, 1, 2, 3, 4, 5])
>>> snapper(2.3)
2
>>> snapper(2.7)
3
>>> snapper(2.5)  # exactly the middle of 2 and 3; snaps to 2
2
```

### *class* hum.util.SnapToChromatic(base_tuning=440)

Bases: [`object`](https://docs.python.org/3/builtins/functions.html#object)

Snap to the nearest chromatic note in a tempered scale.

### hum.util.getmodulename(obj, default='')

Get name of module of object

### hum.util.return_none(\*args, \*\*kwargs)

Return None for any arguments.

### hum.util.round_number(number, round_to=0.001)

Round a number to the nearest multiple of round_to.

### Parameters

- number: float, the number to round.
- round_to: float, the value to round to.

### Returns

- float, the rounded number.

```pycon
>>> round_number(1.234567, 0.01)
1.23
```

Note, the rounder rounds to nearest multiple of round_to, not to the nearest decimal place.

```pycon
>>> round_number(1.234567, 0.001)
1.235
```

### hum.util.round_numbers(items, round_to=0.001, `*`, index_of_item_number=None, egress=None)

Round numbers in an iterable, optionally extracting the number to round from an index.

### Parameters

- items: iterable of numbers or iterable of tuples/lists containing numbers.
- round_to: float, round to the nearest multiple of this value.
- index_of_item_number: int or None. If None, round the item directly;
  otherwise, round the item at this index in each iterable element.

### Returns

- generator yielding items with rounded numbers.

### Examples

```pycon
>>> list(round_numbers([1.23, 3.14159], round_to=0.1))
[1.2, 3.1]
```

```pycon
>>> items = [(1.234, 'one'), (3.14159, 'three')]
>>> list(round_numbers(items, round_to=0.1, index_of_item_number=0))
[[1.2, 'one'], [3.1, 'three']]
```

### hum.util.scale_frequencies(scale=(0, 2, 4, 5, 7, 9, 11), `*`, tuning=440.0, octave_range=(0, 10))

Get frequencies for a given scale.

* **Parameters:**
  * **scale** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[[`float`](https://docs.python.org/3/builtins/functions.html#float) | [`int`](https://docs.python.org/3/builtins/functions.html#int)]) – A list of integers representing the scale.
    For example, (0, 2, 4, 5, 7, 9, 11) corresponds to the C major scale.
  * **tuning** – The tuning frequency (default is 440 Hz).
  * **octave_range** – A tuple of two integers representing the range of octaves.
* **Returns:**
  A list of frequencies corresponding to the notes in the given scale.

### hum.util.scale_snapper(scale=(0, 2, 4, 5, 7, 9, 11), `*`, tuning=440.0, octave_range=(0, 10))

Snap frequency to the nearest midi note of the midi_nodes list, modulo 12.

### hum.util.simple_chunker(a, chk_size, `*`, include_tail=True)

Chunks an iterable into non-overlapping chunks of size `chk_size`.

#### NOTE
This chunker is simpler, but also less efficient than `chunk_iterable`.
It does have the extra `include_tail` argument, though.
Though note that you can get the effect of `include_tail=False` in `chunk_iterable`
by using `filter(lambda x: len(x) == chk_size, chunk_iterable(...))`.

* **Parameters:**
  * **a** ([`Iterable`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterable)[`T`]) – The iterable to be chunked.
  * **chk_size** ([`int`](https://docs.python.org/3/builtins/functions.html#int)) – The size of each chunk.
  * **include_tail** ([`bool`](https://docs.python.org/3/builtins/functions.html#bool)) – If True, includes the remaining elements as the last chunk
    even if they are fewer than `chk_size`. Defaults to True.
* **Return type:**
  [`Iterator`](https://docs.python.org/3/library/collections.abc.html#collections.abc.Iterator)[[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)[`T`, [`...`](https://docs.python.org/3/builtins/constants.html#Ellipsis)]]
* **Returns:**
  An iterator of tuples, where each tuple is a chunk of size `chk_size`
  (or fewer elements if `include_tail` is True).

### Examples

```pycon
>>> list(simple_chunker(range(8), 3))
[(0, 1, 2), (3, 4, 5), (6, 7)]
>>> list(simple_chunker(range(8), 3, include_tail=False))
[(0, 1, 2), (3, 4, 5)]
```

### hum.util.tempered_semitone_frequencies(tuning=440.0, octave_range=(0, 10), digits=5)

Get a sorted list of frequencies for a given tuning and octave range.

* **Parameters:**
  * **tuning** – The tuning frequency (default is 440 Hz).
    It corresponds to A4 (that is, the 69th MIDI note).
  * **octave_range** – 

    A tuple of two integers representing the range of octaves.

    The first integer is the starting octave (inclusive), and the second integer is the ending octave (exclusive).
    For example, (0, 10) will generate frequencies from C0 to B9.
    The default is (0, 10), which covers a wide range of frequencies.
* **Returns:**
  A sorted list of frequencies in the specified octave range. The first (i.e. .[0]) frequency will correspond to a C.

```pycon
>>> frequencies = tempered_semitone_frequencies()
>>> len(frequencies)
120
>>> frequencies
[8.1758, 8.66196, 9.17702, 9.72272, ..., 7040.0, 7458.62018, 7902.13282]
```


# _autosummary/hum.utils.html.md

# hum.utils

General utils

### Modules

| [`date_ticks`](_autosummary/hum.utils.date_ticks.html.md#module-hum.utils.date_ticks)   | Date utils   |
|-------------------------------------------------------------------------------------------|--------------|
| [`plotting`](_autosummary/hum.utils.plotting.html.md#module-hum.utils.plotting)       | Plot utils   |


# _autosummary/hum.utils.date_ticks.html.md

# hum.utils.date_ticks

Date utils

### Functions

| [`largest_unit_that_changes_at_every_tick`](_autosummary/hum.utils.date_ticks.html.md#hum.utils.date_ticks.largest_unit_that_changes_at_every_tick)(...)   | Returns the largest time unit for which each time tick changes.   |
|-------------------------------------------------------------------------------------------------|-------------------------------------------------------------------|
| `str_ticks`(ticks, ticks_unit[, ...])                                                           |                                                                   |
| `strftime_format_for_ticks`(ticks, ticks_unit)                                                  |                                                                   |
| [`strftime_with_precision`](_autosummary/hum.utils.date_ticks.html.md#hum.utils.date_ticks.strftime_with_precision)(tick, format[, ...])   | Returns a formatted string for a datetime (tick).                 |
| `unit_aligned_ticks`(ticks, ticks_unit)                                                         |                                                                   |
| `utc_datetime_from_val_and_unit`(val, unit)                                                     |                                                                   |

### hum.utils.date_ticks.largest_unit_that_changes_at_every_tick(ticks, ticks_unit)

Returns the largest time unit for which each time tick changes.

* **Parameters:**
  * **ticks** – The list of ticks
  * **ticks_unit** – 

    The unit of the elements of ticks, expressed in seconds. For example, if the list
    contains hours, unit=3600, if minutes, unit=60, if seconds unit=1,
    if milliseconds unit=0.001.
    > Note:
    > : You can also use a string to express the unit, as long as it’s recognized by the
    >   unit_str_to_unit_in_seconds dict. Keys recognized:
    >   [‘day’, ‘hour’, ‘h’, ‘minute’, ‘mn’, ‘second’, ‘s’, ‘millisecond’, ‘ms’, ‘microsecond’, ‘us’]
* **Returns:**

### hum.utils.date_ticks.strftime_with_precision(tick, format, sub_secs_precision=2)

Returns a formatted string for a datetime (tick).

* **Parameters:**
  * **tick** – The datetime for this tick
  * **format** – The formatting string
  * **sub_secs_precision** – Number of digits to used for sub-seconds.
    If None, will choose it “smartly/dynamically”
* **Returns:**
  Formatted string


# _autosummary/hum.utils.plotting.html.md

# hum.utils.plotting

Plot utils

### Functions

| [`disp_wf`](_autosummary/hum.utils.plotting.html.md#hum.utils.plotting.disp_wf)(wf[, sr, autoplay, wf_plot_func])   | Display waveform in Jupyter notebook   |
|----------------------------------------------------------------------------------------------|----------------------------------------|
| [`getmodulename`](_autosummary/hum.utils.plotting.html.md#hum.utils.plotting.getmodulename)(obj[, default])               | Get name of module of object           |
| `plot_wf`(wf[, sr, figsize, offset_s, ax])                                                   |                                        |

### hum.utils.plotting.disp_wf(wf, sr=44100, autoplay=False, wf_plot_func=<function plot_wf>)

Display waveform in Jupyter notebook

* **Parameters:**
  * **wf** (*array-like*) – Waveform to display
  * **sr** ([*int*](https://docs.python.org/3/builtins/functions.html#int) *,* *optional*) – Sample rate of waveform, by default 44100
  * **autoplay** ([*bool*](https://docs.python.org/3/builtins/functions.html#bool) *,* *optional*) – Whether to autoplay the audio, by default False
  * **wf_plot_func** (*function* *,* *optional*) – Function to plot the waveform, by default plot_wf (other example: plt.specgram)

### hum.utils.plotting.getmodulename(obj, default='')

Get name of module of object


# ai-agents.html.md

# For AI agents

`hum` ships artifacts for coding agents alongside its code. This page lists
them, says where each lives in the repository, and points at the
machine-readable copies of this documentation.

## Skills

Skills are folders holding a `SKILL.md` (the [Agent Skills](https://agentskills.io) format): a description that tells an agent when to use it and a body with the procedure. Install one into your agent with `gh skill` (any host: `--agent claude-code`, `copilot`, `cursor`, `codex`, `gemini`), or use the copy bundled in the wheel.

### `hum-dev`

Use when developing or modifying the `hum` package itself — changing the `Synth` engine (`hum/pyo_util.py`), adding synth functions (`hum/pyo_synths.py`, `hum/synth_funcs.py`), touching the plotting/chunking utilities, editing what `hum/__init__.py` exports, or adjusting packaging/CI. Triggers on editing files under the hum repo, “add a synth to hum”, “fix the Synth class”, or changing hum’s dependencies/extras.

Source: [`.claude/skills/hum-dev`](https://github.com/thorwhalen/hum/tree/HEAD/.claude/skills/hum-dev).

### `hum-usage`

Use when you need to synthesize or manipulate audio in Python with `hum` — build a synthesizer from a function, change parameters (“knobs”) in real time, record those changes as timestamped events, replay them, or render them to audio (WAV) bytes. Triggers on “make a synth”, “play a tone/sine”, “real-time audio parameters”, “record/replay synth events”, “render events to audio/WAV”, “transpose/compose an event sequence”. Requires the audio engine: `pip install hum[audio]` (pyo needs portaudio/portmidi).

Source: [`.claude/skills/hum-usage`](https://github.com/thorwhalen/hum/tree/HEAD/.claude/skills/hum-usage).

## Instruction files

Files agents read before working in this repository.

- [`.claude/CLAUDE.md`](https://github.com/thorwhalen/hum/tree/HEAD/.claude/CLAUDE.md): read by Claude Code

## Machine-readable documentation

This site publishes the same documentation in forms that fit an agent’s context window:

- [`llms.txt`](https://thorwhalen.github.io/hum/llms.txt): an index of every page with a one-line description ([llms.txt](https://llmstxt.org) format)
- [`hum.md`](https://thorwhalen.github.io/hum/hum.md): the whole documentation as one Markdown file
- `<page>.html.md`: a rendered Markdown twin of every page, advertised from each page’s `<head>` with `<link rel="alternate" type="text/markdown">`
- [`objects.inv`](https://thorwhalen.github.io/hum/objects.inv): the Sphinx inventory: a symbol-to-URL index (`sphobjinv convert plain objects.inv -`)


# about-this-build.html.md

# About this build

This documentation was built on **2026-12-29 21:12 UTC** from commit e3effc0 on branch master, for **hum 1.0.17** (from pyproject.toml).

#### WARNING
The documentation and the package may be misaligned:

- The documented version (1.0.17) is behind the latest release on PyPI (1.0.18): `pip install hum` gives newer code than these docs describe.

## Source

|                     |                                          |
|---------------------|------------------------------------------|
| Commit              | e3effc00ba0636c3169571103f3d161b86235e1b |
| Branch              | master                                   |
| Tags at this commit | none                                     |
| Working tree        | clean                                    |
| Remote              | https://github.com/thorwhalen/hum        |

## Continuous integration

|              |                                                                               |
|--------------|-------------------------------------------------------------------------------|
| Repository   | thorwhalen/hum                                                                |
| Run          | 52614629751                                                                   |
| Ref          | refs/heads/master                                                             |
| Event commit | e3effc00ba0636c3169571103f3d161b86235e1b (in the history of the built commit) |

## Tools

|          |         |
|----------|---------|
| epythet  | 0.2.36  |
| Sphinx   | 9.1.1   |
| docutils | 0.22.4  |
| Python   | 3.12.16 |

## Configuration as resolved

|               |                           |
|---------------|---------------------------|
| theme         | auto (Sphinx theme furo)  |
| accent        | #486300                   |
| api_generator | autosummary               |
| ignore        | tests/, scrap/, examples/ |
| agent_outputs | true                      |
| aggregates    | md                        |
| ai_artifacts  | true                      |

## Package on PyPI

Latest release: 1.0.18, newer than the documented version (1.0.17).

## Reproduce

```bash
git clone https://github.com/thorwhalen/hum && cd hum
git checkout e3effc00ba0636c3169571103f3d161b86235e1b
pip install "epythet==0.2.36"
epythet quickstart . --ignore tests/ scrap/ examples/
```

The same data, for machines: build_info.json (schema version 1).


