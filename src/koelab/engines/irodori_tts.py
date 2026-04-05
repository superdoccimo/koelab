"""Irodori-TTS engine wrapper."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from koelab.engines.base_tts import BaseTTSEngine
from koelab.runtime_checks import runtime_status_for_engine


def _check_dependencies() -> None:
    """Check that Irodori-TTS dependencies are installed."""
    status = runtime_status_for_engine("irodori_tts")
    if status is not None and not status.runtime_ready:
        detail = ", ".join(status.missing_dependencies)
        msg = f"Missing dependencies: {detail}. Install with: {status.install_hint}"
        raise ImportError(msg)


class IrodoriTTSEngine(BaseTTSEngine):
    """Text-to-speech using Irodori-TTS."""

    def __init__(self) -> None:
        self._device = "cpu"
        self._repo_dir: Path | None = None
        self._checkpoint_path: Path | None = None
        self._sample_rate = 48000

    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Validate the local Irodori-TTS runtime and checkpoint."""
        _check_dependencies()

        import torch

        if device == "auto":
            if torch.cuda.is_available():
                self._device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"
        else:
            self._device = device

        self._repo_dir = model_dir / "irodori-tts-repo"
        if not self._repo_dir.exists():
            msg = f"Irodori-TTS repo not found in {model_dir}. Run 'koelab pull irodori-tts' first."
            raise FileNotFoundError(msg)

        infer_script = self._repo_dir / "infer.py"
        if not infer_script.exists():
            msg = f"Irodori-TTS inference script not found at {infer_script}"
            raise FileNotFoundError(msg)

        checkpoint_path = model_dir / "model.safetensors"
        if not checkpoint_path.exists():
            msg = (
                f"Irodori-TTS checkpoint not found in {model_dir}. "
                "Run 'koelab pull irodori-tts' first."
            )
            raise FileNotFoundError(msg)

        self._checkpoint_path = checkpoint_path

    def _build_command(
        self,
        text: str,
        output: Path,
        *,
        reference: Path | None = None,
        language: str | None = None,
        caption: str | None = None,
        no_ref: bool = False,
        num_steps: int = 40,
        seed: int | None = None,
    ) -> list[str]:
        if self._repo_dir is None or self._checkpoint_path is None:
            msg = "Irodori-TTS model is not loaded."
            raise RuntimeError(msg)

        cmd = [
            sys.executable,
            str(self._repo_dir / "infer.py"),
            "--checkpoint",
            str(self._checkpoint_path),
            "--text",
            text,
            "--output-wav",
            str(output),
            "--model-device",
            self._device,
            "--codec-device",
            self._device,
            "--model-precision",
            "fp32",
            "--codec-precision",
            "fp32",
            "--num-steps",
            str(num_steps),
            "--no-show-timings",
        ]

        if caption:
            cmd.extend(["--caption", caption])

        if reference is not None:
            cmd.extend(["--ref-wav", str(reference)])
        else:
            cmd.append("--no-ref")

        if no_ref and reference is None and "--no-ref" not in cmd:
            cmd.append("--no-ref")

        if seed is not None:
            cmd.extend(["--seed", str(seed)])

        return cmd

    def synthesize(
        self,
        text: str,
        output: Path,
        *,
        reference: Path | None = None,
        language: str | None = None,
        caption: str | None = None,
        no_ref: bool = False,
        num_steps: int = 40,
        seed: int | None = None,
    ) -> Path:
        """Synthesize speech via Irodori-TTS's upstream inference CLI."""
        if self._repo_dir is None or self._checkpoint_path is None:
            msg = "Irodori-TTS model is not loaded."
            raise RuntimeError(msg)

        if reference is not None and no_ref:
            msg = "reference and no_ref cannot be used together."
            raise ValueError(msg)

        output.parent.mkdir(parents=True, exist_ok=True)
        cmd = self._build_command(
            text,
            output,
            reference=reference,
            language=language,
            caption=caption,
            no_ref=no_ref,
            num_steps=num_steps,
            seed=seed,
        )
        result = subprocess.run(
            cmd,
            cwd=str(self._repo_dir),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            detail = result.stderr.strip() or result.stdout.strip() or "unknown error"
            msg = f"Irodori-TTS inference failed: {detail}"
            raise RuntimeError(msg)

        if not output.exists():
            msg = f"Irodori-TTS did not produce output: {output}"
            raise RuntimeError(msg)

        return output

    def unload(self) -> None:
        """Release local state."""
        self._repo_dir = None
        self._checkpoint_path = None

    @property
    def is_loaded(self) -> bool:
        return self._checkpoint_path is not None

    @property
    def sample_rate(self) -> int:
        return self._sample_rate
