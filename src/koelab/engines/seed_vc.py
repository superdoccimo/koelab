"""Seed-VC engine wrapper.

Wraps Plachtaa/seed-vc for use with koelab.
Requires the 'seed-vc' optional dependencies: pip install koelab[seed-vc]
"""

from __future__ import annotations

import contextlib
import importlib
import io
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Any

from koelab.engines.base import BaseEngine

# Audio formats that PySoundFile cannot read (need ffmpeg conversion)
_NEEDS_FFMPEG = {".m4a", ".m4b", ".aac", ".ogg", ".wma"}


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


def _convert_to_wav(src: Path, tmp_dir: Path) -> Path:
    """Convert audio to wav using ffmpeg if needed.

    Returns the original path if conversion is not needed or ffmpeg is unavailable.
    """
    if src.suffix.lower() not in _NEEDS_FFMPEG:
        return src

    if shutil.which("ffmpeg") is None:
        return src  # fall back to librosa's audioread

    wav_path = tmp_dir / f"{src.stem}.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(src), "-ar", "22050", "-ac", "1", str(wav_path)],
        capture_output=True,
    )
    if wav_path.exists():
        return wav_path
    return src


def _patch_bigvgan(repo_dir: Path) -> None:
    """Patch BigVGAN for compatibility with newer huggingface_hub.

    Newer huggingface_hub removed `proxies` and `resume_download` kwargs
    from `_from_pretrained`. This patches the signature to accept them as optional.
    """
    bigvgan_path = repo_dir / "modules" / "bigvgan" / "bigvgan.py"
    if not bigvgan_path.exists():
        return
    content = bigvgan_path.read_text(encoding="utf-8")
    # Only patch if the old signature is present
    if "proxies: Optional[Dict],\n" in content and "resume_download: bool,\n" in content:
        content = content.replace(
            "proxies: Optional[Dict],", "proxies: Optional[Dict] = None,"
        )
        content = content.replace(
            "resume_download: bool,", "resume_download: bool = False,"
        )
        # Remove proxies/resume_download from hf_hub_download calls
        content = content.replace(
            "                proxies=proxies,\n                resume_download=resume_download,\n",
            "",
        )
        bigvgan_path.write_text(content, encoding="utf-8")


def _normalize_audio_peak(audio_data: Any) -> Any:
    """Keep output peaks within a safe range before saving."""
    import numpy as np

    if hasattr(audio_data, "detach"):
        audio_arr = audio_data.detach().cpu().numpy()
    else:
        audio_arr = np.asarray(audio_data)

    if audio_arr.size == 0:
        return audio_arr

    peak = float(np.max(np.abs(audio_arr)))
    if peak <= 0.999:
        return audio_arr

    return (audio_arr / peak) * 0.999


class SeedVCEngine(BaseEngine):
    """Seed-VC v2 voice conversion engine."""

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._dtype: Any = None
        self._model_dir: Path | None = None
        self._tmp_dir: tempfile.TemporaryDirectory | None = None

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

        self._dtype = torch.float32 if self._device == "cpu" else torch.float16
        self._model_dir = model_dir

        # Check for required checkpoint files
        cfm_path = model_dir / "cfm_small.pth"
        ar_path = model_dir / "ar_base.pth"

        if not cfm_path.exists() or not ar_path.exists():
            msg = f"Model files not found in {model_dir}. Run 'koelab pull seed-vc' first."
            raise FileNotFoundError(msg)

        # Check for seed-vc repo code
        repo_dir = model_dir / "seed-vc-repo"
        if not repo_dir.exists():
            msg = (
                f"Inference code not found at {repo_dir}. "
                "Run 'koelab remove seed-vc && koelab pull seed-vc' to re-download."
            )
            raise FileNotFoundError(msg)

        # Add seed-vc repo to sys.path for imports
        repo_str = str(repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        # Patch BigVGAN for huggingface_hub compatibility
        _patch_bigvgan(repo_dir)

        # Load models using the seed-vc v2 pipeline
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*weight_norm.*", category=FutureWarning)
            self._model = self._load_v2_models(
                repo_dir=repo_dir,
                cfm_path=cfm_path,
                ar_path=ar_path,
            )

        from rich.console import Console

        Console().print(f"[green]Seed-VC loaded on {self._device}[/green]")

    def _load_v2_models(
        self, repo_dir: Path, cfm_path: Path, ar_path: Path
    ) -> Any:
        """Load the v2 model wrapper and checkpoints."""
        import torch
        import yaml
        from hydra.utils import instantiate
        from omegaconf import DictConfig

        # Load config from the cloned repo
        config_path = repo_dir / "configs" / "v2" / "vc_wrapper.yaml"
        if not config_path.exists():
            msg = f"Config not found: {config_path}"
            raise FileNotFoundError(msg)

        # Change to repo dir so relative imports within seed-vc work
        original_cwd = os.getcwd()
        try:
            os.chdir(str(repo_dir))

            with open(config_path) as f:
                cfg = DictConfig(yaml.safe_load(f))

            vc_wrapper = instantiate(cfg)
            vc_wrapper.load_checkpoints(
                ar_checkpoint_path=str(ar_path),
                cfm_checkpoint_path=str(cfm_path),
            )
            device = torch.device(self._device)
            vc_wrapper.to(device)
            vc_wrapper.eval()

            vc_wrapper.setup_ar_caches(
                max_batch_size=1,
                max_seq_len=4096,
                dtype=self._dtype,
                device=device,
            )
        finally:
            os.chdir(original_cwd)

        return vc_wrapper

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

        import soundfile as sf
        import torch

        from rich.console import Console

        console = Console()
        console.print(f"[dim]Source: {source}[/dim]")
        console.print(f"[dim]Reference: {reference}[/dim]")
        console.print(f"[dim]Steps: {diffusion_steps}, Similarity: {similarity}[/dim]")

        # Convert m4a/aac to wav if needed
        self._tmp_dir = tempfile.TemporaryDirectory()
        tmp_path = Path(self._tmp_dir.name)
        source = _convert_to_wav(source, tmp_path)
        reference = _convert_to_wav(reference, tmp_path)

        # Run seed-vc v2 inference
        device = torch.device(self._device)
        generator = self._model.convert_voice_with_streaming(
            source_audio_path=str(source),
            target_audio_path=str(reference),
            diffusion_steps=diffusion_steps,
            length_adjust=length_adjust,
            intelligebility_cfg_rate=similarity,  # upstream typo preserved
            similarity_cfg_rate=similarity,
            top_p=0.9,
            temperature=1.0,
            repetition_penalty=1.0,
            convert_style=False,
            anonymization_only=False,
            device=device,
            dtype=self._dtype,
            stream_output=True,
        )

        # Collect all outputs from the streaming generator
        full_audio = None
        with io.StringIO() as captured_stdout, contextlib.redirect_stdout(captured_stdout):
            for _partial, full_audio in generator:
                pass

        if full_audio is None:
            msg = "Voice conversion produced no output."
            raise RuntimeError(msg)

        save_sr, audio_data = full_audio
        audio_data = _normalize_audio_peak(audio_data)

        # Save output
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output), audio_data, save_sr)
        console.print(f"[green]Saved: {output}[/green]")

        # Cleanup temp files
        self._tmp_dir.cleanup()
        self._tmp_dir = None

        return output

    def unload(self) -> None:
        """Unload model from memory."""
        self._model = None
        if self._tmp_dir is not None:
            self._tmp_dir.cleanup()
            self._tmp_dir = None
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
