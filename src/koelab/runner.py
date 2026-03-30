"""Model runner: load engines and run inference."""

from __future__ import annotations

from pathlib import Path

from rich.console import Console

from koelab.engines.base import BaseEngine
from koelab.registry import get_model_info

console = Console()

# Engine class map
ENGINE_MAP: dict[str, type[BaseEngine]] = {}


def _get_engine_class(engine_name: str) -> type[BaseEngine]:
    """Lazily import and return the engine class."""
    if engine_name in ENGINE_MAP:
        return ENGINE_MAP[engine_name]

    if engine_name == "seed_vc":
        from koelab.engines.seed_vc import SeedVCEngine

        ENGINE_MAP[engine_name] = SeedVCEngine
        return SeedVCEngine

    msg = f"Unknown engine: {engine_name}"
    raise ValueError(msg)


def run(
    model_name: str,
    source: Path,
    output: Path,
    *,
    reference: Path | None = None,
    device: str = "auto",
    diffusion_steps: int = 25,
    length_adjust: float = 1.0,
    similarity: float = 0.7,
) -> Path:
    """Run voice conversion.

    Args:
        model_name: Name of the model to use.
        source: Path to the source audio file.
        output: Path to save the converted audio.
        reference: Path to the reference voice audio file.
        device: Device to use (auto/cuda/cpu/mps).
        diffusion_steps: Number of diffusion steps.
        length_adjust: Length adjustment factor.
        similarity: Similarity/CFG rate.

    Returns:
        Path to the output file.
    """
    info = get_model_info(model_name)
    if info is None:
        console.print(f"[red]Error:[/red] Model '{model_name}' is not installed.")
        console.print(f"Run [bold]koelab pull {model_name}[/bold] first.")
        raise SystemExit(1)

    if reference is None:
        console.print("[red]Error:[/red] --reference is required for voice conversion.")
        raise SystemExit(1)

    engine_name = info["engine"]
    model_dir = Path(info["path"])

    engine_cls = _get_engine_class(engine_name)
    engine = engine_cls()

    console.print(f"[dim]Loading {model_name}...[/dim]")
    engine.load(model_dir, device=device)

    try:
        result = engine.convert(
            source=source,
            reference=reference,
            output=output,
            diffusion_steps=diffusion_steps,
            length_adjust=length_adjust,
            similarity=similarity,
        )
    finally:
        engine.unload()

    return result
