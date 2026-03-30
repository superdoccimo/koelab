"""Tests for koelab config."""

from koelab.config import MODEL_REGISTRY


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
        "engine",
        "sample_rate",
    }
    for name, meta in MODEL_REGISTRY.items():
        missing = required_fields - set(meta.keys())
        assert not missing, f"Model '{name}' missing fields: {missing}"
