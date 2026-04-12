"""Tests for koelab model registry."""

from pathlib import Path

from koelab import registry


def test_load_manifest_empty(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    manifest = registry._load_manifest()
    assert manifest == {}


def test_save_and_load_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    registry._save_manifest({"seed-vc": {"version": "v2", "engine": "seed_vc", "path": "/tmp"}})
    manifest = registry._load_manifest()
    assert "seed-vc" in manifest
    assert manifest["seed-vc"]["version"] == "v2"


def test_get_model_info_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    assert registry.get_model_info("nonexistent") is None


def test_get_model_info_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    registry._save_manifest(
        {"seed-vc": {"version": "v2", "engine": "seed_vc", "path": str(tmp_path / "seed-vc")}}
    )
    info = registry.get_model_info("seed-vc")
    assert info is not None
    assert info["engine"] == "seed_vc"


def test_remove_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    model_dir = tmp_path / "test-model"
    model_dir.mkdir()
    registry._save_manifest(
        {"test-model": {"version": "v1", "engine": "test", "path": str(model_dir)}}
    )
    result = registry.remove("test-model")
    assert result is True
    assert not model_dir.exists()
    assert registry.get_model_info("test-model") is None


def test_remove_not_installed(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    result = registry.remove("nonexistent")
    assert result is False


def test_pull_unknown_model(tmp_path, monkeypatch):
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path)
    result = registry.pull("unknown-model-xyz")
    assert result is False


def test_materialize_file_falls_back_to_copy(tmp_path, monkeypatch):
    calls = []
    src = tmp_path / "src.bin"
    dest = tmp_path / "dest" / "dest.bin"

    monkeypatch.setattr(Path, "mkdir", lambda self, parents=False, exist_ok=False: None)
    monkeypatch.setattr(Path, "exists", lambda self: False)
    monkeypatch.setattr(
        Path, "symlink_to", lambda self, target: (_ for _ in ()).throw(OSError("symlink blocked"))
    )
    monkeypatch.setattr(
        "koelab.registry.os.link",
        lambda source, target: (_ for _ in ()).throw(OSError("hardlink blocked")),
    )
    monkeypatch.setattr(
        "koelab.registry.shutil.copy2", lambda source, target: calls.append((source, target))
    )

    registry._materialize_file(src, dest)

    assert calls == [(src, dest)]
