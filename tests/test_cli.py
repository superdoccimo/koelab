"""Tests for koelab CLI."""

import re
import sys
import uuid
from pathlib import Path
from types import ModuleType, SimpleNamespace


def _strip_ansi(s: str) -> str:
    """Remove ANSI escape codes from a string."""
    return re.sub(r"\x1b\[[0-9;]*m", "", s)

from typer.testing import CliRunner

from koelab.cli import (
    _configure_windows_asyncio_for_server,
    _parse_audio_device,
    _portaudio_hint,
    app,
    serve,
)
from koelab.runtime_checks import RuntimeStatus

runner = CliRunner()


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "0.1.0" in result.stdout


def test_help():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "Ollama for Voice" in result.stdout


def test_no_args_shows_help():
    result = runner.invoke(app, [])
    # typer exits with code 0 or 2 for no-args help
    assert result.exit_code in (0, 2)
    assert "koelab" in result.stdout


def test_list_empty(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("koelab.config.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("koelab.config.get_models_dir", lambda: models_dir)
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: models_dir)
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "No models installed" in result.stdout


def test_models_command():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "seed-vc" in result.stdout


def test_info_command():
    result = runner.invoke(app, ["info", "seed-vc"])
    assert result.exit_code == 0
    assert "Plachtaa" in result.stdout


def test_info_xtts_v2_shows_license_note():
    result = runner.invoke(app, ["info", "xtts-v2"])
    assert result.exit_code == 0
    assert "CPML" in result.stdout
    assert "THIRD_PARTY_NOTICES.md" in result.stdout
    assert "Not documented" in result.stdout


def test_info_unknown_model():
    result = runner.invoke(app, ["info", "nonexistent-model"])
    assert result.exit_code == 1


def test_search_command():
    result = runner.invoke(app, ["search", "voice"])
    assert result.exit_code == 0
    assert "seed-vc" in result.stdout


def test_search_no_results():
    result = runner.invoke(app, ["search", "zzzznonexistent"])
    assert result.exit_code == 0
    assert "No models found" in result.stdout


def test_models_includes_openvoice():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "openvoice" in result.stdout


def test_models_includes_irodori_tts():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "irodori-tts" in result.stdout


def test_models_includes_xtts_v2():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "xtts-v2" in result.stdout


def test_validate_registry_command():
    result = runner.invoke(app, ["validate-registry"])
    assert result.exit_code == 0
    assert "Registry validation passed" in result.stdout


def test_validate_registry_command_rejects_bad_file():
    path = Path.cwd() / f"test-invalid-registry-{uuid.uuid4().hex}.json"
    try:
        path.write_text('{"version": 1, "models": {"bad": {}}}', encoding="utf-8")
        result = runner.invoke(app, ["validate-registry", "--file", str(path)])
    finally:
        path.unlink(missing_ok=True)
    assert result.exit_code == 1
    assert "Registry validation failed" in result.stdout


def test_doctor_reports_runtime_issues(monkeypatch):
    monkeypatch.setattr(
        "koelab.runtime_checks.doctor_snapshot",
        lambda: {
            "python": "3.14.0",
            "ffmpeg": False,
            "git": True,
            "irodori-tts": RuntimeStatus(
                runtime_ready=False,
                missing_dependencies=["dacvae"],
                install_hint='pip install -e ".[irodori]"',
            ).to_dict(),
            "xtts-v2": RuntimeStatus(
                runtime_ready=True,
                missing_dependencies=[],
                install_hint=None,
            ).to_dict(),
        },
    )

    result = runner.invoke(app, ["doctor"])

    assert result.exit_code == 1
    assert "irodori-tts" in result.stdout
    assert "dacvae" in result.stdout
    assert "FFmpeg" in result.stdout


def test_live_help_includes_save_output():
    result = runner.invoke(app, ["live", "--help"])
    assert result.exit_code == 0
    assert "save-output" in _strip_ansi(result.stdout)


def test_speak_command(monkeypatch):
    called = {}

    def _fake_speak(**kwargs):
        called.update(kwargs)

    monkeypatch.setattr("koelab.runner.speak", _fake_speak)

    result = runner.invoke(
        app,
        [
            "speak",
            "irodori-tts",
            "--text",
            "こんにちは",
            "--output",
            "speech.wav",
            "--language",
            "ja",
            "--no-ref",
        ],
    )

    assert result.exit_code == 0
    assert called["model_name"] == "irodori-tts"
    assert called["text"] == "こんにちは"
    assert called["language"] == "ja"
    assert called["no_ref"] is True


def test_speak_command_rejects_reference_with_no_ref():
    result = runner.invoke(
        app,
        [
            "speak",
            "irodori-tts",
            "--text",
            "こんにちは",
            "--output",
            "speech.wav",
            "--reference",
            "ref.wav",
            "--no-ref",
        ],
    )

    assert result.exit_code == 1


def test_parse_audio_device():
    assert _parse_audio_device(None) is None
    assert _parse_audio_device("  ") is None
    assert _parse_audio_device("3") == 3
    assert _parse_audio_device("Built-in Mic") == "Built-in Mic"


def test_portaudio_hint():
    assert _portaudio_hint("Illegal combination of I/O devices [PaErrorCode -9993]")
    assert _portaudio_hint("Invalid device [PaErrorCode -9996]")
    assert _portaudio_hint("Something else") is None


def test_configure_windows_asyncio_for_server(monkeypatch):
    called = {}

    class _SelectorPolicy:
        pass

    monkeypatch.setattr("koelab.cli.sys.platform", "win32")
    monkeypatch.setattr("asyncio.WindowsSelectorEventLoopPolicy", _SelectorPolicy, raising=False)
    monkeypatch.setattr("asyncio.get_event_loop_policy", lambda: object())
    monkeypatch.setattr(
        "asyncio.set_event_loop_policy",
        lambda policy: called.setdefault("policy", policy),
    )

    _configure_windows_asyncio_for_server()

    assert isinstance(called["policy"], _SelectorPolicy)


def test_serve_sets_short_shutdown_timeouts(monkeypatch):
    called = {}

    def _fake_run(app, **kwargs):
        called["app"] = app
        called["kwargs"] = kwargs

    monkeypatch.setattr(
        "koelab.cli._configure_windows_asyncio_for_server",
        lambda: called.setdefault("configured", True),
    )
    monkeypatch.setitem(sys.modules, "uvicorn", SimpleNamespace(run=_fake_run))

    fake_server = ModuleType("koelab.server")
    fake_server.app = object()
    monkeypatch.setitem(sys.modules, "koelab.server", fake_server)

    serve(host="0.0.0.0", port=9999)

    assert called["configured"] is True
    assert called["kwargs"]["host"] == "0.0.0.0"
    assert called["kwargs"]["port"] == 9999
    assert called["kwargs"]["timeout_keep_alive"] == 1
    assert called["kwargs"]["timeout_graceful_shutdown"] == 2


def test_remove_not_installed(tmp_path, monkeypatch):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: models_dir)
    result = runner.invoke(app, ["remove", "nonexistent"])
    assert result.exit_code == 1


def test_run_missing_source(tmp_path):
    result = runner.invoke(
        app,
        [
            "run",
            "seed-vc",
            "--input",
            str(tmp_path / "missing.wav"),
            "--output",
            str(tmp_path / "out.wav"),
            "--reference",
            str(tmp_path / "ref.wav"),
        ],
    )
    assert result.exit_code == 1
    assert "not found" in result.stdout
