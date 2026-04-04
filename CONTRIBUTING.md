# Contributing to koelab

`koelab` accepts code contributions and model registry additions. For reproducible installs,
use an isolated Python environment such as `venv` or `uv`.

## Development setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev,api]"
```

If you prefer `uv`, that is also fine.

## Before opening a PR

Run the local checks:

```bash
ruff check src/ tests/
ruff format --check src/ tests/
pytest tests/ -v --tb=short
koelab validate-registry
```

On some Windows setups, `pytest` may need an explicit workspace-local temp directory:

```bash
pytest tests/ -v --tb=short --basetemp=tmp_pytest_local
```

If you touch optional runtime setup or TTS integrations, also run:

```bash
koelab doctor
```

## Adding a model to the registry

Model definitions live in `registry/models.json`.

When adding or editing a model entry:

- Keep the registry key and the model `name` field identical.
- Use `task_type: "voice-conversion"` for source-audio conversion models.
- Use `task_type: "tts"` for text-to-speech models.
- Choose an `engine` that already exists in `src/koelab/engines/`.
- Include the upstream author, license, and source links.
- Add `repo_dir_name` when the model also needs an upstream Git repository checkout.
- Add or update tests if the registry change introduces new behavior.
- Update `README.md` and `THIRD_PARTY_NOTICES.md` when attribution or usage guidance changes.

The bundled registry must pass:

```bash
koelab validate-registry
```

## Scope guidance

Good contributions:

- New model integrations with tests and documentation
- Registry metadata improvements
- CLI, WebUI, and API usability improvements
- Stability fixes for Windows, Linux, and macOS

Please avoid:

- Removing upstream attribution
- Adding models with unclear redistribution terms
- Shipping features that only work with undocumented manual steps

## Maintainer note

For public release prep, launch messaging, and video / GitHub release alignment,
see `RELEASING.md`.
