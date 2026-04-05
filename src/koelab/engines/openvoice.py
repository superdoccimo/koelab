"""OpenVoice v2 voice conversion engine.

Uses MyShell's OpenVoice ToneColorConverter for voice cloning.
GitHub: https://github.com/myshell-ai/OpenVoice
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path

from koelab.engines.base import BaseEngine


def _check_dependencies() -> None:
    """Check that OpenVoice dependencies are installed."""
    missing = []
    for mod in ["torch", "librosa", "soundfile", "scipy", "wavmark", "faster_whisper", "langid"]:
        if importlib.util.find_spec(mod) is None:
            missing.append(mod)
    if missing:
        msg = (
            f"Missing dependencies: {', '.join(missing)}. "
            "Install with: pip install koelab[openvoice]"
        )
        raise ImportError(msg)


class OpenVoiceEngine(BaseEngine):
    """Voice conversion using OpenVoice v2 ToneColorConverter."""

    def __init__(self) -> None:
        self._converter = None
        self._device = None
        self._repo_dir: Path | None = None
        self._ckpt_dir: Path | None = None
        self._sr = 22050

    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load OpenVoice v2 model."""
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

        self._repo_dir = model_dir / "openvoice-repo"
        if not self._repo_dir.exists():
            msg = f"OpenVoice repo not found in {model_dir}. Run 'koelab pull openvoice' first."
            raise FileNotFoundError(msg)
        repo_str = str(self._repo_dir)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        config_path = model_dir / "config.json"
        ckpt_path = model_dir / "checkpoint.pth"
        if not config_path.exists() or not ckpt_path.exists():
            msg = (
                f"OpenVoice model files not found in {model_dir}. "
                "Run 'koelab pull openvoice' first."
            )
            raise FileNotFoundError(msg)

        try:
            from openvoice.api import ToneColorConverter
        except ImportError as exc:
            msg = "Failed to import OpenVoice runtime. Install with: pip install koelab[openvoice]"
            raise ImportError(msg) from exc

        self._converter = ToneColorConverter(str(config_path), device=self._device)
        self._converter.load_ckpt(str(ckpt_path))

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
        """Convert voice using OpenVoice tone color transfer."""
        from openvoice import se_extractor

        if self._converter is None:
            msg = "OpenVoice model is not loaded."
            raise RuntimeError(msg)

        output.parent.mkdir(parents=True, exist_ok=True)
        tau = max(0.05, 1.0 - similarity)

        with tempfile.TemporaryDirectory(prefix="koelab-openvoice-") as tmp_dir:
            target_dir = Path(tmp_dir)
            target_se, _ = se_extractor.get_se(
                str(reference),
                self._converter,
                target_dir=str(target_dir),
            )
            source_se, _ = se_extractor.get_se(
                str(source),
                self._converter,
                target_dir=str(target_dir),
            )
            self._converter.convert(
                audio_src_path=str(source),
                src_se=source_se,
                tgt_se=target_se,
                output_path=str(output),
                tau=tau,
            )

        return output

    def unload(self) -> None:
        """Unload model from memory."""
        self._converter = None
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
        return self._converter is not None

    @property
    def sample_rate(self) -> int:
        return self._sr
