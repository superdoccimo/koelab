"""Model registry: pull, list, remove models."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from koelab.config import MODEL_REGISTRY, get_cache_dir, get_models_dir

console = Console()


def _manifest_path() -> Path:
    return get_models_dir() / "manifest.json"


def _load_manifest() -> dict:
    path = _manifest_path()
    if path.exists():
        return json.loads(path.read_text())
    return {}


def _save_manifest(manifest: dict) -> None:
    path = _manifest_path()
    path.write_text(json.dumps(manifest, indent=2))


def pull(model_name: str) -> bool:
    """Download a model from HuggingFace.

    Returns True if successful.
    """
    if model_name not in MODEL_REGISTRY:
        console.print(f"[red]Error:[/red] Unknown model '{model_name}'")
        console.print(f"Available models: {', '.join(MODEL_REGISTRY.keys())}")
        return False

    meta = MODEL_REGISTRY[model_name]
    manifest = _load_manifest()

    if model_name in manifest:
        console.print(f"[yellow]Model '{model_name}' is already installed.[/yellow]")
        console.print("Use [bold]koelab remove {model_name}[/bold] first to reinstall.")
        return True

    model_dir = get_models_dir() / model_name
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = str(get_cache_dir())

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Download main model files
        for file_info in meta["files"]:
            task_desc = f"Pulling {file_info['desc']}..."
            progress.add_task(task_desc, total=None)
            local_path = hf_hub_download(
                repo_id=meta["hf_repo"],
                filename=file_info["src"],
                cache_dir=cache_dir,
            )
            # Symlink into model dir for easy access
            dest = model_dir / Path(file_info["src"]).name
            if not dest.exists():
                dest.symlink_to(local_path)

        # Download auxiliary model files
        for aux in meta.get("aux_repos", []):
            task_desc = f"Pulling {Path(aux['file']).name}..."
            progress.add_task(task_desc, total=None)
            local_path = hf_hub_download(
                repo_id=aux["repo"],
                filename=aux["file"],
                cache_dir=cache_dir,
            )
            dest = model_dir / Path(aux["file"]).name
            if not dest.exists():
                dest.symlink_to(local_path)

    manifest[model_name] = {
        "version": meta["version"],
        "engine": meta["engine"],
        "path": str(model_dir),
    }
    _save_manifest(manifest)

    console.print(f"[green]Successfully pulled {model_name}[/green]")
    return True


def list_models() -> None:
    """List installed models."""
    manifest = _load_manifest()

    table = Table(title="Installed Models")
    table.add_column("Name", style="bold cyan")
    table.add_column("Version")
    table.add_column("Engine")
    table.add_column("Path")

    if not manifest:
        console.print(
            "[dim]No models installed. Run [bold]koelab pull <model>[/bold] to start.[/dim]"
        )
        console.print()
        available_table = Table(title="Available Models")
        available_table.add_column("Name", style="bold cyan")
        available_table.add_column("Description")
        for name, meta in MODEL_REGISTRY.items():
            available_table.add_row(name, meta["description"])
        console.print(available_table)
        return

    for name, info in manifest.items():
        table.add_row(name, info["version"], info["engine"], info["path"])

    console.print(table)


def remove(model_name: str) -> bool:
    """Remove an installed model.

    Returns True if successful.
    """
    manifest = _load_manifest()

    if model_name not in manifest:
        console.print(f"[red]Error:[/red] Model '{model_name}' is not installed.")
        return False

    model_dir = Path(manifest[model_name]["path"])
    if model_dir.exists():
        shutil.rmtree(model_dir)

    del manifest[model_name]
    _save_manifest(manifest)

    console.print(f"[green]Removed {model_name}[/green]")
    return True


def get_model_info(model_name: str) -> dict | None:
    """Get info about an installed model."""
    manifest = _load_manifest()
    return manifest.get(model_name)
