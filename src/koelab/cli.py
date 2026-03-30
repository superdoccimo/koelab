"""koelab CLI - Ollama for Voice."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from koelab import __version__

app = typer.Typer(
    name="koelab",
    help="Ollama for Voice - unified CLI for voice conversion models.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def version_callback(value: bool) -> None:
    if value:
        console.print(f"koelab {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool | None = typer.Option(
        None, "--version", "-v", help="Show version.", callback=version_callback, is_eager=True
    ),
) -> None:
    """koelab - Ollama for Voice."""


@app.command()
def pull(
    model: str = typer.Argument(help="Model name to pull (e.g. seed-vc)"),
) -> None:
    """Download a voice model."""
    from koelab.registry import pull as do_pull

    success = do_pull(model)
    if not success:
        raise typer.Exit(1)


@app.command("list")
def list_cmd() -> None:
    """List installed models."""
    from koelab.registry import list_models

    list_models()


@app.command()
def remove(
    model: str = typer.Argument(help="Model name to remove"),
) -> None:
    """Remove an installed model."""
    from koelab.registry import remove as do_remove

    success = do_remove(model)
    if not success:
        raise typer.Exit(1)


@app.command()
def run(
    model: str = typer.Argument(help="Model name to use (e.g. seed-vc)"),
    source: Path = typer.Option(..., "--input", "-i", help="Source audio file"),
    output: Path = typer.Option(..., "--output", "-o", help="Output audio file"),
    reference: Path = typer.Option(..., "--reference", "-r", help="Reference voice audio file"),
    device: str = typer.Option("auto", "--device", "-d", help="Device: auto/cuda/cpu/mps"),
    steps: int = typer.Option(25, "--steps", "-s", help="Diffusion steps (higher = better)"),
    length_adjust: float = typer.Option(1.0, "--length-adjust", help="Length adjustment factor"),
    similarity: float = typer.Option(0.7, "--similarity", help="Similarity/CFG rate (0.0-1.0)"),
) -> None:
    """Convert voice using a model."""
    from koelab.runner import run as do_run

    if not source.exists():
        console.print(f"[red]Error:[/red] Source file not found: {source}")
        raise typer.Exit(1)

    if not reference.exists():
        console.print(f"[red]Error:[/red] Reference file not found: {reference}")
        raise typer.Exit(1)

    do_run(
        model_name=model,
        source=source,
        output=output,
        reference=reference,
        device=device,
        diffusion_steps=steps,
        length_adjust=length_adjust,
        similarity=similarity,
    )


@app.command()
def models() -> None:
    """Show all available models."""
    from rich.table import Table

    from koelab.config import MODEL_REGISTRY
    from koelab.registry import get_model_info

    table = Table(title="Available Models")
    table.add_column("Name", style="bold cyan")
    table.add_column("Description")
    table.add_column("Version")
    table.add_column("Output SR")
    table.add_column("Installed", justify="center")

    for name, meta in MODEL_REGISTRY.items():
        installed = "yes" if get_model_info(name) else ""
        table.add_row(
            name,
            meta["description"],
            meta["version"],
            f"{meta['sample_rate']} Hz",
            installed,
        )

    console.print(table)
