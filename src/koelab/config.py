"""Configuration and paths for koelab."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import platformdirs

# Remote registry URL (raw GitHub content)
REGISTRY_URL = "https://raw.githubusercontent.com/superdoccimo/koelab/main/registry/models.json"
REGISTRY_CACHE_SECONDS = 3600  # Re-fetch at most once per hour
_REGISTRY_REQUIRED_MODEL_FIELDS = {
    "name",
    "description",
    "version",
    "author",
    "license",
    "tags",
    "size",
    "languages",
    "hf_repo",
    "files",
    "aux_repos",
    "task_type",
    "engine",
    "sample_rate",
    "input_format",
    "output_format",
    "realtime",
    "min_vram",
}
_REGISTRY_ALLOWED_TASK_TYPES = {"voice-conversion", "tts"}
_REGISTRY_ENGINES_BY_TASK = {
    "voice-conversion": {"seed_vc", "openvoice"},
    "tts": {"irodori_tts", "xtts_v2"},
}


def get_data_dir() -> Path:
    """Return the koelab data directory (~/.koelab)."""
    path = Path(platformdirs.user_data_dir("koelab", appauthor=False))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Return the directory where models are stored."""
    path = get_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir() -> Path:
    """Return the HuggingFace cache directory for koelab."""
    path = get_data_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _local_registry_path() -> Path:
    """Return the path to the bundled registry file."""
    return Path(__file__).resolve().parent.parent.parent / "registry" / "models.json"


def get_bundled_registry_path() -> Path:
    """Return the path to the bundled model registry file."""
    return _local_registry_path()


def _cached_registry_path() -> Path:
    """Return the path to the cached remote registry."""
    return get_data_dir() / "registry_cache.json"


def _fetch_remote_registry() -> dict | None:
    """Fetch the model registry from GitHub. Returns None on failure."""
    import time

    cache_path = _cached_registry_path()

    # Check if cache is fresh enough
    if cache_path.exists():
        age = time.time() - cache_path.stat().st_mtime
        if age < REGISTRY_CACHE_SECONDS:
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass

    # Fetch from remote
    try:
        req = urllib.request.Request(REGISTRY_URL, headers={"User-Agent": "koelab"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        # Cache it
        cache_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data
    except Exception:
        # Fall back to stale cache if available
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                pass
        return None


def _load_local_registry() -> dict:
    """Load the bundled registry file."""
    path = _local_registry_path()
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"version": 1, "models": {}}


def _validate_registry_file_entries(
    model_name: str,
    entries: list[Any],
    *,
    field_name: str,
) -> list[str]:
    errors: list[str] = []
    if not isinstance(entries, list):
        return [f"Model '{model_name}' field '{field_name}' must be a list."]

    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            errors.append(f"Model '{model_name}' field '{field_name}[{index}]' must be an object.")
            continue
        missing = {"src", "desc"} - set(entry.keys())
        if missing:
            errors.append(
                f"Model '{model_name}' field '{field_name}[{index}]' "
                f"missing keys: {sorted(missing)}."
            )
    return errors


def validate_registry_document(document: dict[str, Any]) -> list[str]:
    """Validate a registry JSON document and return a list of problems."""
    errors: list[str] = []

    version = document.get("version")
    if not isinstance(version, int) or version < 1:
        errors.append("Registry field 'version' must be a positive integer.")

    models = document.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("Registry field 'models' must be a non-empty object.")
        return errors

    for model_name, meta in models.items():
        if not isinstance(model_name, str) or not model_name.strip():
            errors.append("Registry model keys must be non-empty strings.")
            continue
        if not isinstance(meta, dict):
            errors.append(f"Model '{model_name}' must be an object.")
            continue

        missing = _REGISTRY_REQUIRED_MODEL_FIELDS - set(meta.keys())
        if missing:
            errors.append(f"Model '{model_name}' missing fields: {sorted(missing)}.")
            continue

        if meta.get("name") != model_name:
            errors.append(f"Model '{model_name}' field 'name' must match the registry key.")

        task_type = meta.get("task_type")
        if task_type not in _REGISTRY_ALLOWED_TASK_TYPES:
            errors.append(
                f"Model '{model_name}' has unsupported task_type '{task_type}'. "
                f"Allowed values: {sorted(_REGISTRY_ALLOWED_TASK_TYPES)}."
            )
        else:
            engine = meta.get("engine")
            allowed_engines = _REGISTRY_ENGINES_BY_TASK[task_type]
            if engine not in allowed_engines:
                errors.append(
                    f"Model '{model_name}' has engine '{engine}' which is not valid for task_type "
                    f"'{task_type}'. Allowed values: {sorted(allowed_engines)}."
                )

        sample_rate = meta.get("sample_rate")
        if not isinstance(sample_rate, int) or sample_rate <= 0:
            errors.append(f"Model '{model_name}' field 'sample_rate' must be a positive integer.")

        if not isinstance(meta.get("realtime"), bool):
            errors.append(f"Model '{model_name}' field 'realtime' must be true or false.")

        for field_name in (
            "description",
            "version",
            "author",
            "license",
            "size",
            "input_format",
            "output_format",
            "min_vram",
        ):
            value = meta.get(field_name)
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"Model '{model_name}' field '{field_name}' must be a non-empty string."
                )

        for field_name in ("languages", "tags"):
            values = meta.get(field_name)
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(v, str) and v.strip() for v in values)
            ):
                errors.append(
                    f"Model '{model_name}' field '{field_name}' "
                    "must be a non-empty list of strings."
                )

        hf_repo = meta.get("hf_repo")
        if not isinstance(hf_repo, str) or not hf_repo.strip():
            errors.append(f"Model '{model_name}' field 'hf_repo' must be a non-empty string.")

        errors.extend(
            _validate_registry_file_entries(model_name, meta.get("files"), field_name="files")
        )

        aux_repos = meta.get("aux_repos")
        if not isinstance(aux_repos, list):
            errors.append(f"Model '{model_name}' field 'aux_repos' must be a list.")
        else:
            for index, entry in enumerate(aux_repos):
                if not isinstance(entry, dict):
                    errors.append(
                        f"Model '{model_name}' field 'aux_repos[{index}]' must be an object."
                    )
                    continue
                missing_aux = {"repo", "file"} - set(entry.keys())
                if missing_aux:
                    errors.append(
                        f"Model '{model_name}' field 'aux_repos[{index}]' "
                        f"missing keys: {sorted(missing_aux)}."
                    )

        github_repo = meta.get("github_repo")
        if github_repo is not None and (
            not isinstance(github_repo, str) or not github_repo.strip()
        ):
            errors.append(
                f"Model '{model_name}' field 'github_repo' "
                "must be a non-empty string when provided."
            )
        if github_repo and not meta.get("repo_dir_name"):
            errors.append(
                f"Model '{model_name}' must define 'repo_dir_name' when 'github_repo' is set."
            )

    return errors


def validate_registry_file(path: Path) -> list[str]:
    """Validate a registry JSON file and return a list of problems."""
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return [f"Registry file not found: {path}"]
    except json.JSONDecodeError as exc:
        return [f"Registry file is not valid JSON: {exc}"]
    except OSError as exc:
        return [f"Failed to read registry file: {exc}"]

    if not isinstance(document, dict):
        return ["Registry root must be a JSON object."]
    return validate_registry_document(document)


def get_model_registry() -> dict[str, dict]:
    """Return the merged model registry (remote + local).

    Remote models take priority. Falls back to bundled registry on network failure.
    """
    # Start with the bundled registry
    local = _load_local_registry()
    models = dict(local.get("models", {}))

    # Overlay remote registry
    remote = _fetch_remote_registry()
    if remote:
        models.update(remote.get("models", {}))

    return models


# Backwards compatibility — lazy-loaded singleton
_MODEL_REGISTRY: dict[str, dict] | None = None


def _get_model_registry_compat() -> dict[str, dict]:
    global _MODEL_REGISTRY
    if _MODEL_REGISTRY is None:
        _MODEL_REGISTRY = get_model_registry()
    return _MODEL_REGISTRY


class _RegistryProxy(dict):
    """Dict-like proxy that lazy-loads the model registry on first access."""

    def _ensure(self):
        if not super().__len__():
            self.update(_get_model_registry_compat())

    def __contains__(self, key):
        self._ensure()
        return super().__contains__(key)

    def __getitem__(self, key):
        self._ensure()
        return super().__getitem__(key)

    def __iter__(self):
        self._ensure()
        return super().__iter__()

    def keys(self):
        self._ensure()
        return super().keys()

    def values(self):
        self._ensure()
        return super().values()

    def items(self):
        self._ensure()
        return super().items()

    def get(self, key, default=None):
        self._ensure()
        return super().get(key, default)

    def __len__(self):
        self._ensure()
        return super().__len__()


MODEL_REGISTRY = _RegistryProxy()
