"""Model runner: load engines and run inference."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias

from rich.console import Console

from koelab.config import MODEL_REGISTRY
from koelab.engines.base import BaseEngine
from koelab.engines.base_tts import BaseTTSEngine
from koelab.registry import get_model_info

console = Console()

# Engine class map
EngineClass: TypeAlias = type[BaseEngine] | type[BaseTTSEngine]
ENGINE_MAP: dict[str, EngineClass] = {}


def _get_engine_class(engine_name: str) -> EngineClass:
    """Lazily import and return the engine class."""
    if engine_name in ENGINE_MAP:
        return ENGINE_MAP[engine_name]

    if engine_name == "seed_vc":
        from koelab.engines.seed_vc import SeedVCEngine

        ENGINE_MAP[engine_name] = SeedVCEngine
        return SeedVCEngine

    if engine_name == "openvoice":
        from koelab.engines.openvoice import OpenVoiceEngine

        ENGINE_MAP[engine_name] = OpenVoiceEngine
        return OpenVoiceEngine

    if engine_name == "irodori_tts":
        from koelab.engines.irodori_tts import IrodoriTTSEngine

        ENGINE_MAP[engine_name] = IrodoriTTSEngine
        return IrodoriTTSEngine

    if engine_name == "xtts_v2":
        from koelab.engines.xtts_v2 import XTTSv2Engine

        ENGINE_MAP[engine_name] = XTTSv2Engine
        return XTTSv2Engine

    msg = f"Unknown engine: {engine_name}"
    raise ValueError(msg)


def _get_task_type(model_name: str, info: dict | None = None) -> str:
    if info and info.get("task_type"):
        return str(info["task_type"])
    meta = MODEL_REGISTRY.get(model_name, {})
    return str(meta.get("task_type", "voice-conversion"))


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

    task_type = _get_task_type(model_name, info)
    if task_type != "voice-conversion":
        console.print(
            f"[red]Error:[/red] Model '{model_name}' is a {task_type} model. "
            f"Use [bold]koelab speak {model_name}[/bold] instead."
        )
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


def speak(
    model_name: str,
    text: str,
    output: Path,
    *,
    reference: Path | None = None,
    language: str | None = None,
    caption: str | None = None,
    no_ref: bool = False,
    device: str = "auto",
    num_steps: int = 40,
    seed: int | None = None,
) -> Path:
    """Run text-to-speech."""
    info = get_model_info(model_name)
    if info is None:
        console.print(f"[red]Error:[/red] Model '{model_name}' is not installed.")
        console.print(f"Run [bold]koelab pull {model_name}[/bold] first.")
        raise SystemExit(1)

    task_type = _get_task_type(model_name, info)
    if task_type != "tts":
        console.print(
            f"[red]Error:[/red] Model '{model_name}' is a {task_type} model. "
            f"Use [bold]koelab run {model_name}[/bold] instead."
        )
        raise SystemExit(1)

    engine_name = info["engine"]
    model_dir = Path(info["path"])

    engine_cls = _get_engine_class(engine_name)
    engine = engine_cls()

    console.print(f"[dim]Loading {model_name}...[/dim]")
    engine.load(model_dir, device=device)

    try:
        result = engine.synthesize(
            text=text,
            output=output,
            reference=reference,
            language=language,
            caption=caption,
            no_ref=no_ref,
            num_steps=num_steps,
            seed=seed,
        )
    finally:
        engine.unload()

    return result
