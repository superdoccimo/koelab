"""koelab CLI - Ollama for Voice."""

from __future__ import annotations

import logging
import sys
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

# Force UTF-8 output on Windows to avoid cp932 encoding errors with Rich
if sys.platform == "win32" and hasattr(sys.stdout, "buffer"):
    import io

    if not isinstance(sys.stdout, io.TextIOWrapper) or sys.stdout.encoding.lower() != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    if not isinstance(sys.stderr, io.TextIOWrapper) or sys.stderr.encoding.lower() != "utf-8":
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

console = Console()


class _IgnoreZeroTaskShutdownTimeout(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return (
            "Cancel 0 running task(s), timeout graceful shutdown exceeded"
            not in record.getMessage()
        )


def _parse_audio_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return int(value) if value.isdigit() else value


def _portaudio_hint(message: str) -> str | None:
    if "Illegal combination of I/O devices" in message or "Invalid device" in message:
        return (
            "Use `koelab audio-devices` and choose an input/output pair from the same host API "
            "(MME, DirectSound, WASAPI, or WDM-KS)."
        )
    return None


def _configure_windows_asyncio_for_server() -> None:
    """Prefer the selector policy on Windows to reduce noisy Proactor disconnect logs."""
    if sys.platform != "win32":
        return

    import asyncio

    if not hasattr(asyncio, "WindowsSelectorEventLoopPolicy"):
        return

    policy = asyncio.get_event_loop_policy()
    if isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
        return
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


def version_callback(value: bool) -> None:
    if value:
        console.print(f"koelab {__version__}")
        raise typer.Exit()


def _print_runtime_status(
    label: str,
    runtime_ready: bool,
    issues: list[str],
    hint: str | None,
) -> None:
    state = "[green]ready[/green]" if runtime_ready else "[yellow]needs setup[/yellow]"
    console.print(f"[bold]{label}[/bold]: {state}")
    if issues:
        console.print(f"[dim]Issues:[/dim] {', '.join(issues)}")
    if hint:
        console.print(f"[dim]Fix:[/dim] {hint}")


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
def validate_registry(
    file: Path | None = typer.Option(
        None,
        "--file",
        help="Path to a registry JSON file. Defaults to the bundled registry.",
    ),
) -> None:
    """Validate a model registry file."""
    from koelab.config import get_bundled_registry_path, validate_registry_file

    target = file or get_bundled_registry_path()
    errors = validate_registry_file(target)
    if errors:
        console.print(f"[red]Registry validation failed:[/red] {target}")
        for problem in errors:
            console.print(f" - {problem}")
        raise typer.Exit(1)

    console.print(f"[green]Registry validation passed.[/green] {target}")


@app.command()
def doctor(
    model: str | None = typer.Argument(
        None,
        help="Optional model name to check (for example: irodori-tts or xtts-v2).",
    ),
) -> None:
    """Inspect optional runtime dependencies."""
    from koelab.config import MODEL_REGISTRY
    from koelab.runtime_checks import doctor_snapshot, runtime_status_for_engine

    snapshot = doctor_snapshot()
    console.print(f"[bold]Python:[/bold] {snapshot['python']}")
    console.print(f"[bold]FFmpeg:[/bold] {'yes' if snapshot['ffmpeg'] else 'no'}")
    console.print(f"[bold]Git:[/bold] {'yes' if snapshot['git'] else 'no'}")
    if not snapshot["ffmpeg"]:
        console.print(
            "[dim]FFmpeg is strongly recommended for .m4a/.aac/.ogg and similar formats.[/dim]"
        )

    if model is not None:
        meta = MODEL_REGISTRY.get(model)
        if meta is None:
            console.print(f"[red]Error:[/red] Unknown model '{model}'.")
            raise typer.Exit(1)
        status = runtime_status_for_engine(str(meta.get("engine", "")))
        if status is None:
            console.print(f"[dim]{model} does not define extra runtime diagnostics.[/dim]")
            return
        _print_runtime_status(
            model, status.runtime_ready, status.missing_dependencies, status.install_hint
        )
        if not status.runtime_ready:
            raise typer.Exit(1)
        return

    overall_ready = True
    for name in ["irodori-tts", "xtts-v2"]:
        status_data = snapshot.get(name)
        if not isinstance(status_data, dict):
            meta = MODEL_REGISTRY[name]
            status = runtime_status_for_engine(str(meta["engine"]))
            if status is None:
                continue
            runtime_ready = status.runtime_ready
            issues = status.missing_dependencies
            hint = status.install_hint
        else:
            runtime_ready = bool(status_data.get("runtime_ready", True))
            issues = list(status_data.get("missing_dependencies", []))
            hint = status_data.get("install_hint")
        _print_runtime_status(name, runtime_ready, issues, hint if isinstance(hint, str) else None)
        overall_ready = overall_ready and runtime_ready

    if not overall_ready:
        raise typer.Exit(1)


@app.command()
def run(
    model: str = typer.Argument(help="Model name to use (e.g. seed-vc)"),
    source: Path = typer.Option(..., "--input", "-i", help="Source audio file"),
    output: Path = typer.Option(..., "--output", "-o", help="Output audio file"),
    reference: Path = typer.Option(..., "--reference", "-r", help="Reference voice audio file"),
    device: str = typer.Option(
        "auto",
        "--device",
        "-d",
        help="Device: auto/cuda/cpu/mps",
    ),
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
def speak(
    model: str = typer.Argument(help="TTS model name to use (e.g. irodori-tts)"),
    text: str = typer.Option(..., "--text", "-t", help="Text to synthesize"),
    output: Path = typer.Option(..., "--output", "-o", help="Output audio file"),
    reference: Path | None = typer.Option(
        None, "--reference", "-r", help="Optional reference voice audio file"
    ),
    language: str | None = typer.Option(
        None, "--language", help="Optional target language code for multilingual TTS"
    ),
    caption: str | None = typer.Option(None, "--caption", help="Optional style text"),
    no_ref: bool = typer.Option(
        False, "--no-ref", help="Synthesize without reference conditioning"
    ),
    device: str = typer.Option("auto", "--device", "-d", help="Device: auto/cuda/cpu/mps"),
    steps: int = typer.Option(40, "--steps", "-s", help="Sampling steps"),
    seed: int | None = typer.Option(None, "--seed", help="Optional sampling seed"),
) -> None:
    """Synthesize speech from text."""
    from koelab.runner import speak as do_speak

    if reference is not None and not reference.exists():
        console.print(f"[red]Error:[/red] Reference file not found: {reference}")
        raise typer.Exit(1)

    if reference is not None and no_ref:
        console.print("[red]Error:[/red] --reference and --no-ref cannot be used together.")
        raise typer.Exit(1)

    if not text.strip():
        console.print("[red]Error:[/red] --text must not be empty.")
        raise typer.Exit(1)

    do_speak(
        model_name=model,
        text=text,
        output=output,
        reference=reference,
        language=language,
        caption=caption,
        no_ref=no_ref,
        device=device,
        num_steps=steps,
        seed=seed,
    )


@app.command("audio-devices")
def audio_devices() -> None:
    """List available audio input/output devices."""
    try:
        import sounddevice as sd
    except ImportError:
        console.print(
            "[red]Error:[/red] sounddevice is not installed. "
            "Install with [bold]koelab[seed-vc][/bold]."
        )
        raise typer.Exit(1)

    default_input, default_output = sd.default.device
    host_apis = sd.query_hostapis()
    for index, dev in enumerate(sd.query_devices()):
        roles = []
        if dev["max_input_channels"] > 0:
            roles.append("input")
        if dev["max_output_channels"] > 0:
            roles.append("output")
        if not roles:
            continue

        defaults = []
        if index == default_input:
            defaults.append("default input")
        if index == default_output:
            defaults.append("default output")

        suffix = f" [{' | '.join(defaults)}]" if defaults else ""
        host_api = host_apis[dev["hostapi"]]["name"]
        console.print(
            f"[cyan]{index}[/cyan]: {dev['name']} ({', '.join(roles)} | {host_api}){suffix}"
        )


@app.command()
def live(
    model: str = typer.Argument(default="seed-vc", help="Model name to use"),
    reference: Path = typer.Option(..., "--reference", "-r", help="Reference voice audio file"),
    device: str = typer.Option(
        "auto",
        "--device",
        "-d",
        help="Device: auto/cuda/cpu/mps",
    ),
    input_device: str | None = typer.Option(
        None, "--input-device", help="Audio input device id or name"
    ),
    output_device: str | None = typer.Option(
        None, "--output-device", help="Audio output device id or name"
    ),
    save_output: Path | None = typer.Option(
        None, "--save-output", help="Optional WAV file to save the converted live output"
    ),
    block_time: float = typer.Option(0.25, "--block-time", help="Block time in seconds"),
    crossfade: float = typer.Option(0.05, "--crossfade", help="Crossfade time in seconds"),
    steps: int = typer.Option(10, "--steps", "-s", help="Diffusion steps (lower = faster)"),
    similarity: float = typer.Option(0.7, "--similarity", help="Similarity/CFG rate (0.0-1.0)"),
    silence_threshold: float = typer.Option(
        0.0, "--silence-threshold", help="Mic silence gate (0=disabled, try 0.005)"
    ),
) -> None:
    """Real-time voice conversion from microphone."""
    from koelab.config import MODEL_REGISTRY
    from koelab.registry import get_model_info

    if not reference.exists():
        console.print(f"[red]Error:[/red] Reference file not found: {reference}")
        raise typer.Exit(1)

    info = get_model_info(model)
    if info is None:
        console.print(f"[red]Error:[/red] Model '{model}' is not installed.")
        console.print(f"Run [bold]koelab pull {model}[/bold] first.")
        raise typer.Exit(1)

    meta = MODEL_REGISTRY.get(model, {})
    if meta.get("task_type", "voice-conversion") != "voice-conversion":
        console.print(f"[red]Error:[/red] Model '{model}' is not a voice conversion model.")
        console.print(f"Use [bold]koelab speak {model}[/bold] instead.")
        raise typer.Exit(1)

    if not meta.get("realtime", False):
        console.print(f"[red]Error:[/red] Model '{model}' does not support real-time conversion.")
        raise typer.Exit(1)

    model_dir = Path(info["path"])
    repo_dir = model_dir / "seed-vc-repo"

    if not repo_dir.exists():
        console.print("[red]Error:[/red] Inference code not found.")
        console.print("Run [bold]koelab remove seed-vc && koelab pull seed-vc[/bold]")
        raise typer.Exit(1)

    from koelab.engines.seed_vc_realtime import RealtimeVC

    rtvc = RealtimeVC(
        block_time=block_time,
        crossfade_time=crossfade,
        diffusion_steps=steps,
        cfg_rate=similarity,
        device=device,
        input_device=_parse_audio_device(input_device),
        output_device=_parse_audio_device(output_device),
        silence_threshold=silence_threshold,
        save_output=save_output,
    )

    console.print("[dim]Loading models...[/dim]")
    rtvc.load_models(repo_dir)

    console.print("[green]koelab live — Real-time voice conversion[/green]")
    console.print(f"[dim]Device: {rtvc.device_name}[/dim]")
    console.print(f"[dim]Reference: {reference}[/dim]")
    console.print(f"[dim]Steps: {steps} | Similarity: {similarity} | Block: {block_time}s[/dim]")
    try:
        rtvc.start(reference)
    except Exception as exc:
        try:
            import sounddevice as sd
        except ImportError:
            raise

        if isinstance(exc, sd.PortAudioError):
            console.print(f"[red]Error:[/red] Failed to open audio stream: {exc}")
            hint = _portaudio_hint(str(exc))
            if hint:
                console.print(f"[dim]{hint}[/dim]")
            console.print(
                "[dim]For real-time mode on laptops, headphones or an external mic "
                "are strongly recommended.[/dim]"
            )
            raise typer.Exit(1) from exc
        raise

    console.print(f"[dim]Input: {rtvc.input_device_name}[/dim]")
    console.print(f"[dim]Output: {rtvc.output_device_name}[/dim]")
    console.print("[dim]Mic level meter will appear below. Speak to verify mic input.[/dim]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    if save_output is not None:
        console.print(f"[dim]Saving live output to: {save_output}[/dim]")
    if silence_threshold <= 0:
        console.print(
            "[yellow]Built-in laptop speakers can leak back into the mic and repeat. "
            "Try headphones first, or start with --silence-threshold 0.002 to 0.006.[/yellow]"
        )

    try:
        import time

        while rtvc.is_running:
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        saved_path = rtvc.stop()
        console.print("\n[green]Stopped.[/green]")
        if saved_path is not None:
            console.print(f"[green]Saved live output:[/green] {saved_path}")


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", "-H", help="Host to bind to"),
    port: int = typer.Option(11435, "--port", "-p", help="Port to bind to"),
) -> None:
    """Start the REST API server."""
    _configure_windows_asyncio_for_server()
    logging.getLogger("uvicorn.error").addFilter(_IgnoreZeroTaskShutdownTimeout())
    try:
        import uvicorn
    except ImportError:
        console.print("[red]Error:[/red] API dependencies not installed.")
        console.print("Run: [bold]pip install koelab\\[api\\][/bold]")
        raise typer.Exit(1)

    from koelab.server import app as api_app  # noqa: F811

    console.print(f"[green]koelab server starting on http://{host}:{port}[/green]")
    console.print(f"[dim]WebUI:    http://{host}:{port}[/dim]")
    console.print(f"[dim]API docs: http://{host}:{port}/docs[/dim]")
    console.print("[dim]Press Ctrl+C to stop[/dim]")
    uvicorn.run(
        api_app,
        host=host,
        port=port,
        access_log=False,
        timeout_keep_alive=1,
        timeout_graceful_shutdown=2,
    )


@app.command()
def models() -> None:
    """Show all available models."""
    from rich.table import Table

    from koelab.config import MODEL_REGISTRY
    from koelab.registry import get_model_info

    table = Table(title="Available Models")
    table.add_column("Name", style="bold cyan")
    table.add_column("Task")
    table.add_column("Description")
    table.add_column("Version")
    table.add_column("Size")
    table.add_column("Installed", justify="center")

    for name, meta in MODEL_REGISTRY.items():
        installed = "yes" if get_model_info(name) else ""
        table.add_row(
            name,
            meta.get("task_type", "voice-conversion"),
            meta.get("description", ""),
            meta.get("version", ""),
            meta.get("size", "?"),
            installed,
        )

    console.print(table)
    console.print("[dim]Use [bold]koelab info <model>[/bold] for details.[/dim]")


@app.command()
def info(
    model: str = typer.Argument(help="Model name to inspect"),
) -> None:
    """Show detailed information about a model."""
    from rich.panel import Panel

    from koelab.config import MODEL_REGISTRY
    from koelab.registry import get_model_info

    if model not in MODEL_REGISTRY:
        console.print(f"[red]Error:[/red] Unknown model '{model}'")
        console.print("Run [bold]koelab models[/bold] to see available models.")
        raise typer.Exit(1)

    meta = MODEL_REGISTRY[model]
    installed = get_model_info(model)

    def _display(value: object, *, unknown: str = "Unknown") -> str:
        if value is None:
            return unknown
        text = str(value).strip()
        if not text or text == "?":
            return unknown
        return text

    lines = []
    lines.append(f"[bold]{meta.get('name', model)}[/bold] ({_display(meta.get('version'))})")
    lines.append(f"{meta.get('description', '')}")
    lines.append("")
    license_name = _display(meta.get("license"))
    lines.append(f"[dim]Author:[/dim]    {_display(meta.get('author'))}")
    lines.append(f"[dim]License:[/dim]   {license_name}")
    lines.append(f"[dim]Task:[/dim]      {_display(meta.get('task_type', 'voice-conversion'))}")
    lines.append(f"[dim]Size:[/dim]      {_display(meta.get('size'))}")
    lines.append(f"[dim]Languages:[/dim] {', '.join(meta.get('languages', ['Unknown']))}")
    lines.append(f"[dim]Min VRAM:[/dim]  {_display(meta.get('min_vram'))}")
    lines.append(f"[dim]Realtime:[/dim]  {'Yes' if meta.get('realtime') else 'No'}")
    lines.append(f"[dim]Tags:[/dim]      {', '.join(meta.get('tags', []))}")
    lines.append(f"[dim]Input:[/dim]     {_display(meta.get('input_format'))}")
    lines.append(
        "[dim]Output:[/dim]    "
        f"{_display(meta.get('output_format'))} @ {_display(meta.get('sample_rate'))} Hz"
    )
    lines.append("")
    if installed:
        lines.append("[green]Installed[/green]")
    else:
        lines.append(f"[yellow]Not installed[/yellow] — run [bold]koelab pull {model}[/bold]")

    if license_name.upper() == "CPML":
        lines.append("")
        lines.append(
            "[yellow]License note:[/yellow] XTTS-v2 uses the Coqui Public Model License (CPML). "
            "Review THIRD_PARTY_NOTICES.md before redistribution, "
            "hosted deployment, or commercial use."
        )

    # Source links
    lines.append("")
    if meta.get("hf_repo"):
        lines.append(f"[dim]HuggingFace:[/dim] https://huggingface.co/{meta['hf_repo']}")
    if meta.get("github_repo"):
        lines.append(f"[dim]GitHub:[/dim]      {meta['github_repo']}")

    console.print(Panel("\n".join(lines), title=f"koelab model: {model}", border_style="cyan"))


@app.command()
def search(
    query: str = typer.Argument(help="Search keyword (matches name, description, tags)"),
) -> None:
    """Search available models by keyword."""
    from rich.table import Table

    from koelab.config import MODEL_REGISTRY
    from koelab.registry import get_model_info

    query_lower = query.lower()
    results = []
    for name, meta in MODEL_REGISTRY.items():
        searchable = " ".join(
            [
                name,
                meta.get("description", ""),
                " ".join(meta.get("tags", [])),
                meta.get("author", ""),
                " ".join(meta.get("languages", [])),
            ]
        ).lower()
        if query_lower in searchable:
            results.append((name, meta))

    if not results:
        console.print(f"[yellow]No models found matching '{query}'[/yellow]")
        console.print("Run [bold]koelab models[/bold] to see all available models.")
        return

    table = Table(title=f"Search results for '{query}'")
    table.add_column("Name", style="bold cyan")
    table.add_column("Description")
    table.add_column("Tags")
    table.add_column("Installed", justify="center")

    for name, meta in results:
        installed = "yes" if get_model_info(name) else ""
        table.add_row(
            name,
            meta.get("description", ""),
            ", ".join(meta.get("tags", [])),
            installed,
        )

    console.print(table)
