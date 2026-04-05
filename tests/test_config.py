"""Tests for koelab config."""

import uuid
from pathlib import Path

from koelab.config import (
    MODEL_REGISTRY,
    get_bundled_registry_path,
    validate_registry_document,
    validate_registry_file,
)


def test_model_registry_has_seed_vc():
    assert "seed-vc" in MODEL_REGISTRY
    meta = MODEL_REGISTRY["seed-vc"]
    assert meta["engine"] == "seed_vc"
    assert meta["sample_rate"] == 22050
    assert len(meta["files"]) > 0


def test_model_registry_has_required_fields():
    required_fields = {
        "name",
        "description",
        "version",
        "hf_repo",
        "files",
        "task_type",
        "engine",
        "sample_rate",
    }
    for name, meta in MODEL_REGISTRY.items():
        missing = required_fields - set(meta.keys())
        assert not missing, f"Model '{name}' missing fields: {missing}"


def test_model_registry_has_openvoice():
    assert "openvoice" in MODEL_REGISTRY
    meta = MODEL_REGISTRY["openvoice"]
    assert meta["engine"] == "openvoice"
    assert meta["realtime"] is False


def test_model_registry_has_irodori_tts():
    assert "irodori-tts" in MODEL_REGISTRY
    meta = MODEL_REGISTRY["irodori-tts"]
    assert meta["engine"] == "irodori_tts"
    assert meta["task_type"] == "tts"
    assert meta["sample_rate"] == 48000


def test_model_registry_has_xtts_v2():
    assert "xtts-v2" in MODEL_REGISTRY
    meta = MODEL_REGISTRY["xtts-v2"]
    assert meta["engine"] == "xtts_v2"
    assert meta["task_type"] == "tts"
    assert meta["sample_rate"] == 24000


def test_bundled_registry_validates_cleanly():
    assert validate_registry_file(get_bundled_registry_path()) == []


def test_validate_registry_document_rejects_invalid_task_type():
    errors = validate_registry_document(
        {
            "version": 1,
            "models": {
                "bad-model": {
                    "name": "bad-model",
                    "description": "Example",
                    "version": "v1",
                    "author": "tester",
                    "license": "MIT",
                    "tags": ["demo"],
                    "size": "1 GB",
                    "languages": ["en"],
                    "hf_repo": "example/demo",
                    "files": [{"src": "model.pth", "desc": "checkpoint"}],
                    "aux_repos": [],
                    "task_type": "unknown",
                    "engine": "seed_vc",
                    "sample_rate": 22050,
                    "input_format": "wav",
                    "output_format": "wav",
                    "realtime": False,
                    "min_vram": "2 GB",
                }
            },
        }
    )
    assert any("unsupported task_type" in error for error in errors)


def test_validate_registry_file_rejects_invalid_json():
    path = Path.cwd() / f"test-invalid-registry-{uuid.uuid4().hex}.json"
    try:
        path.write_text("{not json}", encoding="utf-8")
        errors = validate_registry_file(path)
    finally:
        path.unlink(missing_ok=True)
    assert len(errors) == 1
    assert "not valid JSON" in errors[0]
