"""Tests for XTTS-v2 engine behavior."""

from pathlib import Path

import pytest

from koelab.engines.xtts_v2 import XTTSv2Engine, _transformers_version_supported


def test_transformers_version_supported():
    assert _transformers_version_supported("4.57.0")
    assert _transformers_version_supported("4.99.1")
    assert not _transformers_version_supported("4.56.2")
    assert not _transformers_version_supported("5.4.0")


def test_synthesize_requires_reference():
    engine = XTTSv2Engine()
    engine._model_dir = Path("C:/xtts")
    engine._config = object()
    engine._model = object()

    with pytest.raises(ValueError, match="requires --reference"):
        engine.synthesize("Hello world", Path("C:/out.wav"))


def test_synthesize_rejects_no_ref():
    engine = XTTSv2Engine()
    engine._model_dir = Path("C:/xtts")
    engine._config = object()
    engine._model = object()

    with pytest.raises(ValueError, match="does not support --no-ref"):
        engine.synthesize(
            "Hello world",
            Path("C:/out.wav"),
            no_ref=True,
            reference=Path("C:/ref.wav"),
        )


def test_load_rejects_missing_files(monkeypatch):
    engine = XTTSv2Engine()
    model_dir = Path("C:/youtube/koelab/.server_test_xtts_missing")
    model_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("koelab.engines.xtts_v2._check_dependencies", lambda: None)

    try:
        with pytest.raises(FileNotFoundError, match="Run 'koelab pull xtts-v2' first"):
            engine.load(model_dir, device="cpu")
    finally:
        model_dir.rmdir()


def test_synthesize_rewrites_backend_exception(monkeypatch):
    class _Config:
        temperature = 0.85
        top_p = 0.85
        top_k = 50
        repetition_penalty = 2.0
        length_penalty = 1.0

    class _Model:
        def get_conditioning_latents(self, audio_path):
            del audio_path
            return "latent", "speaker"

        def inference(self, *args, **kwargs):
            del args, kwargs
            raise RuntimeError("backend failed")

    engine = XTTSv2Engine()
    engine._model_dir = Path("C:/xtts")
    engine._config = _Config()
    engine._model = _Model()

    with pytest.raises(RuntimeError, match="XTTS-v2 inference failed: backend failed"):
        engine.synthesize(
            "Hello world",
            Path("C:/out.wav"),
            reference=Path("C:/ref.wav"),
            language="en",
        )


def test_synthesize_writes_wave(monkeypatch):
    writes = {}

    class _Config:
        temperature = 0.85
        top_p = 0.85
        top_k = 50
        repetition_penalty = 2.0
        length_penalty = 1.0

    class _Model:
        def get_conditioning_latents(self, audio_path):
            writes["audio_path"] = audio_path
            return "latent", "speaker"

        def inference(self, text, language, gpt_cond_latent, speaker_embedding, **kwargs):
            writes["text"] = text
            writes["language"] = language
            writes["latent"] = gpt_cond_latent
            writes["speaker"] = speaker_embedding
            writes["kwargs"] = kwargs
            return {"wav": [0.0, 0.1, -0.1]}

    monkeypatch.setattr(
        "koelab.engines.xtts_v2.sf.write",
        lambda path, wav, sr: writes.update(path=path, wav=wav, sr=sr),
    )

    engine = XTTSv2Engine()
    engine._model_dir = Path("C:/xtts")
    engine._config = _Config()
    engine._model = _Model()
    engine._sample_rate = 24000

    output = Path("C:/youtube/koelab/.server_test_xtts_output.wav")
    result = engine.synthesize("Hello world", output, reference=Path("C:/ref.wav"), language="en")

    assert result == output
    assert Path(writes["audio_path"][0]) == Path("C:/ref.wav")
    assert writes["text"] == "Hello world"
    assert writes["language"] == "en"
    assert writes["sr"] == 24000


def test_dependency_check_rejects_transformers_5(monkeypatch):
    monkeypatch.setattr("koelab.runtime_checks._module_exists", lambda _name: True)
    monkeypatch.setattr("koelab.runtime_checks.importlib_metadata.version", lambda name: "5.4.0")

    with pytest.raises(ImportError, match="transformers>=4.57,<5"):
        XTTSv2Engine().load(Path("C:/xtts"), device="cpu")
