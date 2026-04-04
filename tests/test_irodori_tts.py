"""Tests for Irodori-TTS command building."""

from pathlib import Path

from koelab.engines.irodori_tts import IrodoriTTSEngine


def test_build_command_with_reference():
    engine = IrodoriTTSEngine()
    engine._repo_dir = Path("C:/repo")
    engine._checkpoint_path = Path("C:/model/model.safetensors")
    engine._device = "cuda"

    cmd = engine._build_command(
        "こんにちは",
        Path("C:/out.wav"),
        reference=Path("C:/ref.wav"),
        caption=None,
        num_steps=32,
        seed=7,
    )

    assert "--ref-wav" in cmd
    assert "--no-ref" not in cmd
    assert "--seed" in cmd
    assert "32" in cmd


def test_build_command_without_reference_uses_no_ref():
    engine = IrodoriTTSEngine()
    engine._repo_dir = Path("C:/repo")
    engine._checkpoint_path = Path("C:/model/model.safetensors")
    engine._device = "cpu"

    cmd = engine._build_command(
        "こんにちは",
        Path("C:/out.wav"),
        reference=None,
        caption="柔らかい声で",
    )

    assert "--no-ref" in cmd
    assert "--caption" in cmd
