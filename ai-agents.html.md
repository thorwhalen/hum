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
