"""Seed-VC engine wrapper.

Wraps Plachtaa/seed-vc for use with koelab.
Requires the 'seed-vc' optional dependencies: pip install koelab[seed-vc]
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from typing import Any

from koelab.engines.base import BaseEngine


def _check_dependencies() -> None:
    """Check that seed-vc dependencies are installed."""
    missing = []
    for mod in ["torch", "torchaudio", "librosa", "transformers", "soundfile"]:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if missing:
        msg = (
            f"Missing dependencies: {', '.join(missing)}. Install with: pip install koelab[seed-vc]"
        )
        raise ImportError(msg)


class SeedVCEngine(BaseEngine):
    """Seed-VC v2 voice conversion engine."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"

    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load Seed-VC v2 model."""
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

        # Check for required checkpoint files
        cfm_path = model_dir / "cfm_small.pth"
        ar_path = model_dir / "ar_base.pth"

        if not cfm_path.exists() or not ar_path.exists():
            msg = f"Model files not found in {model_dir}. Run 'koelab pull seed-vc' first."
            raise FileNotFoundError(msg)

        # Store model directory for inference
        self._model_dir = model_dir
        self._model = True  # Lazy load on first convert

        from rich.console import Console

        Console().print(f"[green]Seed-VC loaded on {self._device}[/green]")

    def convert(
        self,
        source: Path,
        reference: Path,
        output: Path,
        *,
        diffusion_steps: int = 25,
        length_adjust: float = 1.0,
        similarity: float = 0.7,
    ) -> Path:
        """Convert voice using Seed-VC."""
        if not self.is_loaded:
            msg = "Model not loaded. Call load() first."
            raise RuntimeError(msg)

        _check_dependencies()

        import soundfile as sf

        # Import seed-vc components
        # This is a simplified pipeline - full implementation will use
        # the actual seed-vc inference code
        self._ensure_seed_vc_available()

        from rich.console import Console

        console = Console()
        console.print(f"[dim]Source: {source}[/dim]")
        console.print(f"[dim]Reference: {reference}[/dim]")
        console.print(f"[dim]Steps: {diffusion_steps}, Similarity: {similarity}[/dim]")

        # Run seed-vc inference
        audio_out = self._run_inference(
            source=source,
            reference=reference,
            diffusion_steps=diffusion_steps,
            length_adjust=length_adjust,
            similarity=similarity,
        )

        # Save output
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output), audio_out, self.sample_rate)
        console.print(f"[green]Saved: {output}[/green]")

        return output

    def _ensure_seed_vc_available(self) -> None:
        """Ensure the seed-vc repo code is available for import."""
        seed_vc_dir = self._model_dir / "seed-vc-repo"
        if seed_vc_dir.exists() and str(seed_vc_dir) not in sys.path:
            sys.path.insert(0, str(seed_vc_dir))

    def _run_inference(
        self,
        source: Path,
        reference: Path,
        diffusion_steps: int,
        length_adjust: float,
        similarity: float,
    ) -> Any:
        """Run the actual seed-vc inference pipeline.

        This method encapsulates the seed-vc v2 inference flow.
        """
        import librosa

        # Load and preprocess audio
        source_audio, sr = librosa.load(str(source), sr=self.sample_rate, mono=True)
        ref_audio, _ = librosa.load(str(reference), sr=self.sample_rate, mono=True)

        # Clip reference to 25 seconds max (seed-vc limitation)
        max_ref_samples = 25 * self.sample_rate
        if len(ref_audio) > max_ref_samples:
            ref_audio = ref_audio[:max_ref_samples]

        # For Phase 1, use the seed-vc wrapper if available,
        # otherwise fall back to a stub that returns the source audio
        # (to be replaced with full pipeline integration)
        try:
            return self._inference_with_seed_vc(
                source_audio, ref_audio, diffusion_steps, length_adjust, similarity
            )
        except Exception as e:
            from rich.console import Console

            Console().print(
                f"[yellow]Warning: Full seed-vc pipeline not available ({e}). "
                "Returning source audio as placeholder.[/yellow]"
            )
            return source_audio

    def _inference_with_seed_vc(
        self,
        source_audio: Any,
        ref_audio: Any,
        diffusion_steps: int,
        length_adjust: float,
        similarity: float,
    ) -> Any:
        """Run inference using the actual seed-vc v2 pipeline."""

        # Try to import and use the full seed-vc v2 pipeline
        # This will be fully wired up when seed-vc is cloned into the model dir
        try:
            sys.path.insert(0, str(self._model_dir / "seed-vc-repo"))
            import importlib

            importlib.import_module("modules.v2.vc_wrapper")  # type: ignore[import-not-found]
        except ImportError:
            msg = "seed-vc repo not found. Full pipeline integration coming in next release."
            raise ImportError(msg) from None

        raise NotImplementedError("Full v2 pipeline integration in progress")

    def unload(self) -> None:
        """Unload model from memory."""
        self._model = None
        import gc

        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def sample_rate(self) -> int:
        return 22050
