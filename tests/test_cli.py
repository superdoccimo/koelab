"""Tests for koelab CLI."""

from typer.testing import CliRunner

from koelab.cli import app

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
    monkeypatch.setattr("koelab.config.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("koelab.registry.get_models_dir", lambda: tmp_path / "models")
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0
    assert "No models installed" in result.stdout


def test_models_command():
    result = runner.invoke(app, ["models"])
    assert result.exit_code == 0
    assert "seed-vc" in result.stdout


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
