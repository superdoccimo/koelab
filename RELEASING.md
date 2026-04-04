# Releasing koelab

This guide is for the maintainer preparing a public GitHub release and a launch
video at the same time.

## Recommended first public positioning

Describe `koelab` as:

- A local voice conversion and TTS workbench
- A privacy-first alternative for users who want more control
- A unified interface for Seed-VC, OpenVoice, Japanese TTS, and multilingual TTS

Avoid describing it as:

- Better than ElevenLabs
- A replacement for every hosted service
- A universal real-time solution for built-in laptop audio

## Pre-release checklist

Before tagging a release:

1. Confirm `git status` only shows intended project files.
2. Make sure no personal or third-party sample audio is staged.
3. Run:

```bash
ruff check src/ tests/
ruff format --check src/ tests/
pytest tests/ -v --tb=short
koelab validate-registry
koelab doctor
```

4. Smoke test the main workflows:
   - `seed-vc` file-to-file conversion
   - WebUI source recording and conversion
   - Real-time CLI with a headset or external mic
   - `irodori-tts` from `/tts`
   - `xtts-v2` from `/tts`
5. Verify `README.md`, `THIRD_PARTY_NOTICES.md`, and install commands still match reality.

## Suggested release title

For a first public release, a conservative title is:

`v0.1.0 - Local voice conversion and TTS workbench`

## Suggested GitHub release body

```md
## Highlights

- Voice conversion with `seed-vc` and `openvoice`
- Real-time CLI voice conversion with device selection and output saving
- WebUI for file conversion, source recording, history, and reference management
- Japanese TTS with `irodori-tts`
- Multilingual / English TTS with `xtts-v2`
- Runtime diagnostics with `koelab doctor`
- Model registry validation and contributor guidance

## Best Use Cases

- Convert an existing recording into another voice
- Record your source voice in the browser and convert it locally
- Generate Japanese speech from text
- Generate English speech from text with a reference voice

## Notes

- Python 3.11 or 3.12 is recommended
- FFmpeg is strongly recommended, especially on Windows
- Real-time mode works best with headphones or an external microphone
- `xtts-v2` is still marked experimental in `koelab`
- Review `THIRD_PARTY_NOTICES.md` before redistribution or commercial use
```

## Suggested video talking points

Keep the video honest and practical:

1. Explain that this is local, not a hosted SaaS.
2. Show file-to-file voice conversion first because it is the most stable path.
3. Show WebUI source recording next because it removes the need to pre-record a source file.
4. Show `/tts` with:
   - `irodori-tts` for Japanese
   - `xtts-v2` for English or multilingual text
5. Show real-time CLI last, with a headset or external mic.
6. Clearly say that built-in laptop mic + speakers is experimental for real-time use.

## Suggested video description points

Include these items in the description:

- What `koelab` does
- Supported model families
- Recommended Python version
- FFmpeg recommendation
- Headset recommendation for real-time mode
- A link to `README.md`
- A link to `THIRD_PARTY_NOTICES.md`

## Support guidance

When asking users to file an issue, ask for:

- `koelab doctor`
- The exact command they ran
- Full terminal or browser error text
- OS, Python version, and GPU or CPU
- Whether they used built-in laptop audio or a headset / external mic
