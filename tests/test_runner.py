"""Tests for koelab runner."""

from pathlib import Path

import pytest

from koelab.runner import _get_engine_class, run, speak


def test_get_seed_vc_engine():
    cls = _get_engine_class("seed_vc")
    from koelab.engines.seed_vc import SeedVCEngine

    assert cls is SeedVCEngine


def test_get_openvoice_engine():
    cls = _get_engine_class("openvoice")
    from koelab.engines.openvoice import OpenVoiceEngine

    assert cls is OpenVoiceEngine


def test_get_irodori_tts_engine():
    cls = _get_engine_class("irodori_tts")
    from koelab.engines.irodori_tts import IrodoriTTSEngine

    assert cls is IrodoriTTSEngine


def test_get_xtts_v2_engine():
    cls = _get_engine_class("xtts_v2")
    from koelab.engines.xtts_v2 import XTTSv2Engine

    assert cls is XTTSv2Engine


def test_get_unknown_engine():
    with pytest.raises(ValueError, match="Unknown engine"):
        _get_engine_class("nonexistent_engine")


def test_run_rejects_tts_model(monkeypatch):
    base = str(Path("tests") / "fixtures" / "irodori")
    monkeypatch.setattr(
        "koelab.runner.get_model_info",
        lambda _name: {
            "engine": "irodori_tts",
            "path": base,
            "task_type": "tts",
        },
    )

    with pytest.raises(SystemExit, match="1"):
        run(
            model_name="irodori-tts",
            source="source.wav",
            output="out.wav",
            reference="ref.wav",
        )


def test_speak_rejects_voice_conversion_model(monkeypatch):
    base = str(Path("tests") / "fixtures" / "seed-vc")
    monkeypatch.setattr(
        "koelab.runner.get_model_info",
        lambda _name: {
            "engine": "seed_vc",
            "path": base,
            "task_type": "voice-conversion",
        },
    )

    with pytest.raises(SystemExit, match="1"):
        speak(
            model_name="seed-vc",
            text="hello",
            output="out.wav",
        )
