# koelab

**Ollama for Voice** — a local voice conversion and TTS workbench.

`koelab` unifies voice conversion, Japanese TTS, multilingual TTS, WebUI workflows,
and real-time CLI workflows in one project. The goal is not to claim better quality
than hosted services, but to provide a practical local alternative with more control,
privacy, and hackability.

[![CI](https://github.com/superdoccimo/koelab/actions/workflows/ci.yml/badge.svg)](https://github.com/superdoccimo/koelab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Quick Start

Use an isolated Python environment. Do not install the audio dependencies into your
global Python unless you intentionally want a shared system-wide setup.

Recommended on Windows with `venv`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install koelab
```

Recommended with `uv`:

```bash
uv venv
uv pip install koelab
```

Notes:

- `koelab` itself does not require `uv`, but using `venv` or `uv` is strongly recommended.
- Some upstream projects such as Irodori-TTS often document `uv` workflows, so users familiar with `uv` can keep using it.
- Installing large voice/TTS dependencies globally can make a Python environment harder to maintain, especially on Windows.
- Python 3.11 and 3.12 are the recommended targets for GitHub users. Python 3.14 can work, but some upstream audio and TTS dependencies are still more experimental there.
- If you are running from this Git checkout, install extras from the local project:
  `pip install -e ".[api]"`, `pip install -e ".[irodori]"`, or `pip install -e ".[xtts]"`.
- The `pip install "koelab[...]"` form is for a published package install from an index such as PyPI.
- Run `koelab doctor` after installing optional runtimes to verify that `irodori-tts` and `xtts-v2` are actually usable in the current environment.
- CLI examples below are written as single-line commands so they can be copied directly in Bash, zsh, and PowerShell.
- If you prefer multi-line commands, Bash / zsh use trailing `\`, while PowerShell uses trailing `` ` ``.

```bash
pip install koelab

# Pull a voice model
koelab pull seed-vc

# Convert voice
koelab run seed-vc --input source.wav --reference target_voice.wav --output converted.wav
```

## FFmpeg

FFmpeg is not strictly required for every workflow, but it is strongly recommended.

- Browser-recorded source audio in the WebUI is saved as WAV, so that path can work without FFmpeg.
- FFmpeg is useful for formats such as `.m4a`, `.aac`, `.ogg`, and `.wma`.
- On Windows, installing FFmpeg ahead of time avoids a lot of audio-format trouble.

Windows users can use [autoffmpeg](https://github.com/superdoccimo/autoffmpeg), a small
PowerShell-based installer that downloads FFmpeg, extracts it, and updates PATH
automatically. The repository README states that it targets Windows 10/11 and should
be run from an elevated PowerShell session.

On Linux, use your package manager if FFmpeg is not already available.

## Docker

```bash
# Build
docker compose build

# Pull model
docker compose run koelab pull seed-vc

# Convert
docker compose run koelab run seed-vc -i /app/audio/source.wav -r /app/audio/reference.wav -o /app/audio/output.wav
```

## Commands

| Command | Description |
|---------|-------------|
| `koelab pull <model>` | Download a voice model |
| `koelab run <model>` | Run voice conversion |
| `koelab speak <model>` | Synthesize speech from text |
| `koelab live <model>` | Real-time voice conversion from mic |
| `koelab audio-devices` | List available audio input/output devices |
| `koelab serve` | Start REST API server + WebUI |
| `koelab doctor [model]` | Inspect optional runtime dependencies and common setup problems |
| `koelab list` | Show installed models |
| `koelab models` | Show all available models (fetches from remote registry) |
| `koelab info <model>` | Show detailed model info (author, license, size, tags) |
| `koelab search <query>` | Search models by keyword |
| `koelab remove <model>` | Remove an installed model |

## Supported Models

| Model | Task | Type | Quality | Speed | Engine |
|-------|------|------|---------|-------|--------|
| `seed-vc` | Voice Conversion | Voice Conversion (v2) | High | Medium | seed-vc |
| `seed-vc-v1` | Voice Conversion | Voice Conversion (v1) | Good | Fast | seed-vc |
| `openvoice` | Voice Conversion | Tone Color Cloning (v2) | Good | Fast | openvoice |
| `irodori-tts` | TTS | Japanese TTS + optional voice cloning | Good | Medium | irodori_tts |
| `xtts-v2` | TTS | Multilingual TTS + cross-language voice cloning | Good | Medium | xtts_v2 |

## Choose the Right Model

Use the model based on your input and goal:

| If you want to... | Use |
|-------------------|-----|
| Convert an existing spoken recording into another voice | `seed-vc` or `openvoice` |
| Convert your microphone speech in real time | `seed-vc` or `seed-vc-v1` |
| Generate Japanese speech from text | `irodori-tts` |
| Generate English or multilingual speech from text in a reference voice | `xtts-v2` |

Important differences:

- `seed-vc` and `openvoice` are audio-to-audio voice conversion models.
- `irodori-tts` and `xtts-v2` are text-to-speech models.
- `irodori-tts` is currently Japanese-focused.
- `xtts-v2` is the better fit when you want to write English text and synthesize speech from it.

## Run Options

```bash
koelab run seed-vc --input source.wav --reference voice.wav --output result.wav --device auto --steps 25 --similarity 0.7 --length-adjust 1.0
```

- `--input`: source audio to convert
- `--reference`: reference voice to clone
- `--output`: output file
- `--device`: `auto`, `cuda`, `cpu`, or `mps`
- `--steps`: diffusion steps (`5-50`, higher is usually better but slower)
- `--similarity`: voice similarity (`0.0-1.0`)
- `--length-adjust`: speed adjustment

## Text-to-Speech

Irodori-TTS is the first TTS engine integrated into koelab. It is a text-to-speech
model, so it uses `koelab speak` instead of `koelab run`.

```bash
# Install Irodori-TTS runtime dependencies
pip install -e ".[irodori]"

# If using a published package instead of a local checkout:
pip install "koelab[irodori]"

# If dacvae resolution fails in your environment:
pip install sentencepiece torchcodec
pip install git+https://github.com/facebookresearch/dacvae

# Pull the base checkpoint
koelab pull irodori-tts

# Synthesize with a reference voice
koelab speak irodori-tts --text "こんにちは。今日はいい天気ですね。" --reference reference.wav --output speech.wav

# Synthesize without a reference voice
koelab speak irodori-tts --text "こんにちは。今日はいい天気ですね。" --no-ref --output speech.wav
```

Notes:

- `irodori-tts` is available from both `koelab speak` and the `/tts` WebUI.
- The integrated model is the base v2 checkpoint from `Aratako/Irodori-TTS-500M-v2`.
- VoiceDesign-style caption control is not registered as a separate model yet, but `koelab speak` already accepts `--caption` for future-compatible engines.
- See `THIRD_PARTY_NOTICES.md` for attribution, model terms, and upstream links.
- If installation is unclear, run `koelab doctor irodori-tts`.

## Multilingual TTS

For English and other multilingual text-to-speech use cases, `koelab` also supports
`xtts-v2` as an experimental engine. This is useful when you want to generate speech
from text without speaking it yourself first, for example when you can write English
text but are not comfortable recording it directly.

```bash
# Install XTTS-v2 runtime dependencies
pip install -e ".[xtts]"

# If using a published package instead of a local checkout:
pip install "koelab[xtts]"

# Pull the multilingual checkpoint
koelab pull xtts-v2

# Generate English speech in the voice of a reference clip
koelab speak xtts-v2 --text "Hello, this is a test for overseas users." --reference reference.wav --language en --output speech_en.wav
```

Notes:

- `xtts-v2` is intended for multilingual TTS, including English.
- `xtts-v2` currently requires `--reference`; `--no-ref` is not supported.
- The `xtts` extra uses the official `coqui-tts` runtime. The older `TTS` PyPI package is limited to older Python versions and is not suitable for Python 3.14.
- `xtts-v2` currently works with `transformers>=4.57,<5`. If you see an `isin_mps_friendly` import error, run `pip install "transformers>=4.57,<5" --upgrade`.
- The underlying model is `coqui/XTTS-v2`, which supports 17 languages including English and Japanese.
- If installation is unclear, run `koelab doctor xtts-v2`.
- Review `THIRD_PARTY_NOTICES.md` before redistribution or commercial use. The XTTS-v2 model is not MIT-licensed.

## Credits

`koelab` provides a unified interface, but the speech generation itself comes from the
upstream model projects. Current TTS integrations include:

- `irodori-tts` built on `Aratako/Irodori-TTS` and `Aratako/Irodori-TTS-500M-v2`
- `xtts-v2` built on `coqui/XTTS-v2` via the Coqui TTS runtime

See `THIRD_PARTY_NOTICES.md` for attribution, license details, and upstream links.

## Common Workflows

Japanese text to speech:

```bash
koelab speak irodori-tts --text "こんにちは。今日はいい天気ですね。" --reference reference.wav --output speech_ja.wav
```

English text to speech with a reference voice:

```bash
koelab speak xtts-v2 --text "Hello, this is a test for overseas users." --reference reference.wav --language en --output speech_en.wav
```

Convert an existing recording into another voice:

```bash
koelab run seed-vc --input source.wav --reference target_voice.wav --output converted.wav
```

This matters if you can write English text but do not want to record English speech yourself.
In that case, `xtts-v2` is usually more useful than `seed-vc`.

## Licenses and Third-Party Models

`koelab` itself is MIT-licensed, but integrated models may use different licenses.

- `irodori-tts` is based on MIT-licensed upstream code and model weights.
- `xtts-v2` is not MIT-licensed. Review its upstream model terms before redistribution, hosted deployment, or commercial use.
- Always review [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) before publishing a product built on top of these models.

Do not assume that `koelab`'s repository license automatically applies to every integrated model.

## Voice Cloning Ethics

Only use reference audio that you have the right to use.

- Do not clone someone else's voice without explicit consent.
- Do not use synthetic speech for impersonation, fraud, harassment, or misinformation.
- If you publish generated audio, make sure you understand the upstream model terms and your local legal requirements.

## Known Limitations

- Real-time voice conversion works best with headphones or an external microphone.
- Built-in laptop speakers can leak into built-in microphones and cause feedback or repeated converted audio.
- `irodori-tts` is currently best for Japanese text.
- `xtts-v2` is experimental in `koelab` and still needs real-world validation across different Windows and GPU environments.
- Hosted services such as ElevenLabs will usually still be stronger for polished long-form generation and out-of-the-box voice quality.
- Some upstream models may change their dependencies, runtime behavior, or license terms over time.

## Real-time Voice Conversion

Real-time mode works best with a headset or an external microphone.
Built-in laptop speakers can feed the converted voice back into the built-in mic,
which causes repeats, mixed audio, or aggressive silence-gate tuning.

If you are testing on a laptop with a built-in mic and built-in speakers,
please treat speaker playback as experimental. File-based conversion is the
stable path. Real-time mode becomes much more reliable with headphones or an
external microphone.

```bash
# Convert your voice in real-time through the microphone
koelab live seed-vc -r reference_voice.wav

# List audio devices first if you need to choose a mic or speaker
koelab audio-devices

# Options
koelab live seed-vc --reference voice.wav --device auto --input-device 1 --output-device 3 --save-output live.wav --steps 10 --similarity 0.7 --block-time 0.25 --silence-threshold 0.003
```

Notes:

- `--reference`: target voice to clone
- `--device`: `auto`, `cuda`, `cpu`, or `mps` (GPU recommended)
- `--input-device`: input device id or name
- `--output-device`: output device id or name
- `--save-output`: save the converted live output as WAV
- `--steps`: diffusion steps (lower is faster)
- `--similarity`: voice similarity (`0.0-1.0`)
- `--block-time`: audio block size in seconds
- `--crossfade`: crossfade time between audio blocks in seconds
- `--silence-threshold`: start low; higher values cut quiet speech
- On Windows, choose input/output devices from the same host API when possible.
  `koelab audio-devices` shows the API name such as `MME`, `DirectSound`, `WASAPI`, or `WDM-KS`.
- Use `--save-output live.wav` if you want to keep the converted real-time session as a WAV file.
- `--silence-threshold` is only a simple mic gate. It can reduce feedback, but it is not echo cancellation.
- If you want the most reliable real-time behavior, use headphones or an external mic.

What the meter means:

- `Latency: ... ms` means the model is actively converting the mic input.
- `silent` means the silence gate is currently muting the stream.
- If you are talking and it still says `silent`, the gate is too high or the mic level is too low.

Troubleshooting:

- If your converted voice repeats after you stop speaking, your speakers are likely leaking into the mic. Lower speaker volume, use headphones, or raise `--silence-threshold` slightly.
- If nothing is heard and the meter stays `silent`, the gate is too high or the mic input is too low. Lower `--silence-threshold`.
- If you get `Illegal combination of I/O devices` or `Invalid device`, pick an input/output pair from the same host API.
- Real-time speaker playback on laptops should be treated as experimental. File-based conversion is the stable path.

Common laptop symptoms:

| Symptom | Likely cause | What to try |
|--------|--------------|-------------|
| Converted voice repeats after you stop talking | Built-in speakers are feeding back into the built-in mic | Use headphones, lower speaker volume, or slightly raise `--silence-threshold` |
| No converted voice is heard | Silence gate is too high, or the mic input level is too low | Lower `--silence-threshold`, move closer to the mic, or try an external microphone |
| Voice quality becomes choppy or drops badly | The gate is suppressing quiet parts of speech | Lower `--silence-threshold`; use headphones or an external mic instead of pushing the gate higher |
| `PortAudioError: Illegal combination of I/O devices` | Input/output devices come from different host APIs | Choose a matching pair from `koelab audio-devices` |

Recommended troubleshooting order:

1. Run `koelab audio-devices`.
2. Pick an input/output pair from the same host API.
3. Start with `--block-time 0.1` and `--silence-threshold 0.003`.
4. If the meter stays `silent`, lower the threshold.
5. If the converted voice repeats, use headphones or an external mic before pushing the threshold much higher.

## REST API & WebUI

```bash
pip install koelab[api]

# Start server
koelab serve

# Open http://localhost:11435 for voice conversion WebUI
# Open http://localhost:11435/tts for TTS WebUI
# API docs at http://localhost:11435/docs
```

The voice conversion WebUI supports drag-and-drop uploads and browser-side microphone recording for the
source audio. You can record the speech you want to convert directly in the browser,
watch the live mic level and waveform while recording, and keep using an uploaded
reference voice file as the conversion target.

The TTS WebUI is available at `/tts`. It focuses on text-to-speech workflows, saved
reference voices, recent TTS job history, and model-specific controls for `irodori-tts`
and `xtts-v2`.

For voice conversion models such as `seed-vc`, the API keeps the model loaded after the
first request. The first conversion is slower because it includes model warm-up, but
subsequent conversions in the same server process should be noticeably faster.

Current WebUI quality-of-life features:

- Source recording with live mic meter and waveform
- Conversion presets for fast, balanced, and higher-quality runs
- Saved reference voice library for reusing target voices
- Three favorite reference slots for recurring characters or speaker presets
- Session-scoped draft recovery when switching between the VC and TTS pages
- Recent job history with replay, download, and settings reuse
- Dedicated TTS WebUI at `/tts` for `irodori-tts` and `xtts-v2`

API endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/api/health` | Health check |
| `GET` | `/api/models` | List models |
| `GET` | `/api/references` | List saved reference voices |
| `POST` | `/api/references` | Save a reference voice |
| `GET` | `/api/reference-slots` | List favorite saved-reference slots |
| `PUT` | `/api/reference-slots/{slot}` | Assign a saved reference to a favorite slot |
| `DELETE` | `/api/reference-slots/{slot}` | Clear a favorite slot |
| `GET` | `/api/references/{id}/audio` | Read saved reference audio |
| `DELETE` | `/api/references/{id}` | Delete a saved reference voice |
| `GET` | `/api/history` | List recent conversion jobs |
| `GET` | `/api/history/{id}/audio` | Read saved converted audio |
| `DELETE` | `/api/history/{id}` | Delete a history item |
| `POST` | `/api/pull` | Download a model |
| `POST` | `/api/convert` | Convert voice (file upload) |
| `POST` | `/api/speak` | Synthesize speech from text |
| `DELETE` | `/api/models/{name}` | Remove a model |

## Why koelab?

The voice conversion landscape is fragmented:

- **seed-vc** — archived, no updates
- **RVC** — 700+ open issues, abandoned
- **vcclient** — broken on Mac, no Docker, no API
- **GPT-SoVITS** — 800+ open issues, complex setup

koelab unifies them with a single, simple interface — like Ollama did for LLMs.

## Model Registry

koelab uses a remote model registry hosted on GitHub. When you run `koelab models`, it fetches the latest available models automatically (cached for 1 hour).

```bash
# Browse all models
koelab models

# Detailed info about a model
koelab info seed-vc

# Search by keyword
koelab search realtime
```

To add a new model to the registry, submit a PR adding an entry to `registry/models.json`.
Contributor guidance, the PR checklist, and the local validation command are documented in
`CONTRIBUTING.md`.

```bash
# Validate the bundled registry before opening a PR
koelab validate-registry
```

## Before Filing Issues

Please include:

- `koelab doctor`
- The exact command you ran
- The full traceback or browser error text
- Your OS, Python version, and GPU or CPU
- Whether you are using built-in laptop audio or a headset / external mic

For TTS issues, also include:

- `koelab doctor irodori-tts` or `koelab doctor xtts-v2`
- Whether you installed extras from the local checkout or from a published package

## Roadmap

- [x] Phase 1: CLI + seed-vc engine
- [x] Phase 2: REST API + WebUI
- [x] Phase 3: Real-time voice conversion (best with headset/external mic)
- [x] Phase 4: Model registry + community
- [x] Phase 5: OpenVoice v2 engine
- [x] Phase 6: Additional TTS engines (Irodori-TTS, XTTS-v2 experimental)
- [x] Phase 7: Community hardening (registry validation, contribution guide, PR template)
- [x] Phase 8: TTS WebUI

## Requirements

- Python 3.11+ with 3.11 or 3.12 recommended
- CUDA 12.x (for GPU acceleration) or CPU mode
- ~2GB disk space per model
- Headphones or an external mic are recommended for real-time use

## Videos & Articles

Demo videos:

- [日本語版 (YouTube)](https://youtu.be/NEn6e72brvA)
- [English (YouTube)](https://youtu.be/6cP60xo76rQ)

Articles:

- [日本語](https://minokamo.tokyo/2026/04/09/9722/)
- [English](https://betelgeuse.work/koelab/)
- [Español](https://ehrigite.com/koelab/)

## License

MIT
