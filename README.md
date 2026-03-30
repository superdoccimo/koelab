# koelab

**Ollama for Voice** — A unified CLI for voice conversion models.

One command to pull, run, and serve voice models.

[![CI](https://github.com/superdoccimo/koelab/actions/workflows/ci.yml/badge.svg)](https://github.com/superdoccimo/koelab/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

## Quick Start

```bash
pip install koelab

# Pull a voice model
koelab pull seed-vc

# Convert voice
koelab run seed-vc \
  --input source.wav \
  --reference target_voice.wav \
  --output converted.wav
```

## Docker

```bash
# Build
docker compose build

# Pull model
docker compose run koelab pull seed-vc

# Convert
docker compose run koelab run seed-vc \
  -i /app/audio/source.wav \
  -r /app/audio/reference.wav \
  -o /app/audio/output.wav
```

## Commands

| Command | Description |
|---------|-------------|
| `koelab pull <model>` | Download a voice model |
| `koelab list` | Show installed models |
| `koelab models` | Show all available models |
| `koelab run <model>` | Run voice conversion |
| `koelab remove <model>` | Remove an installed model |

## Supported Models

| Model | Type | Quality | Speed |
|-------|------|---------|-------|
| `seed-vc` | Voice Conversion (v2) | High | Medium |
| `seed-vc-v1` | Voice Conversion (v1) | Good | Fast |
| More coming soon... | | | |

## Run Options

```
koelab run seed-vc \
  --input source.wav         # Source audio to convert
  --reference voice.wav      # Reference voice to clone
  --output result.wav        # Output file
  --device auto              # auto/cuda/cpu/mps
  --steps 25                 # Diffusion steps (5-50, higher = better)
  --similarity 0.7           # Voice similarity (0.0-1.0)
  --length-adjust 1.0        # Speed adjustment
```

## Why koelab?

The voice conversion landscape is fragmented:

- **seed-vc** — archived, no updates
- **RVC** — 700+ open issues, abandoned
- **vcclient** — broken on Mac, no Docker, no API
- **GPT-SoVITS** — 800+ open issues, complex setup

koelab unifies them with a single, simple interface — like Ollama did for LLMs.

## Roadmap

- [x] Phase 1: CLI + seed-vc engine
- [ ] Phase 2: REST API + WebUI + RVC engine
- [ ] Phase 3: Real-time voice conversion
- [ ] Phase 4: Model registry + community

## Requirements

- Python 3.11+
- CUDA 12.x (for GPU acceleration) or CPU mode
- ~2GB disk space per model

## License

MIT
