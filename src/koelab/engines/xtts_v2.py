"""XTTS-v2 engine wrapper."""

from __future__ import annotations

import gc
from pathlib import Path

import soundfile as sf

from koelab.engines.base_tts import BaseTTSEngine
from koelab.runtime_checks import runtime_status_for_engine, transformers_version_supported

__all__ = ["XTTSv2Engine", "_transformers_version_supported"]

_transformers_version_supported = transformers_version_supported


def _check_dependencies() -> None:
    """Check that XTTS-v2 runtime dependencies are installed."""
    status = runtime_status_for_engine("xtts_v2")
    if status is not None and not status.runtime_ready:
        detail = ", ".join(status.missing_dependencies)
        msg = f"Missing or incompatible dependencies: {detail}. Install with: {status.install_hint}"
        raise ImportError(msg)


class XTTSv2Engine(BaseTTSEngine):
    """Multilingual text-to-speech using XTTS-v2."""

    def __init__(self) -> None:
        self._device = "cpu"
        self._model_dir: Path | None = None
        self._config_path: Path | None = None
        self._sample_rate = 24000
        self._config = None
        self._model = None

    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load XTTS-v2 directly through Coqui's Python API."""
        _check_dependencies()

        required_files = [
            "config.json",
            "model.pth",
            "vocab.json",
            "speakers_xtts.pth",
            "dvae.pth",
        ]
        missing = [name for name in required_files if not (model_dir / name).exists()]
        if missing:
            msg = (
                f"XTTS-v2 files not found in {model_dir}: {', '.join(missing)}. "
                "Run 'koelab pull xtts-v2' first."
            )
            raise FileNotFoundError(msg)

        import torch
        from TTS.tts.configs.xtts_config import XttsConfig
        from TTS.tts.models.xtts import Xtts

        if device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        elif device in {"cpu", "cuda"}:
            self._device = device
        else:
            # XTTS is primarily tested on CPU/CUDA. Fall back to CPU for unsupported targets.
            self._device = "cpu"

        config = XttsConfig()
        config.load_json(str(model_dir / "config.json"))
        model = Xtts.init_from_config(config)
        model.load_checkpoint(config, checkpoint_dir=str(model_dir), eval=True)
        model.to(self._device)
        model.eval()

        self._model_dir = model_dir
        self._config_path = model_dir / "config.json"
        self._config = config
        self._model = model
        self._sample_rate = int(getattr(config.audio, "output_sample_rate", 24000))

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
        """Synthesize speech via XTTS-v2."""
        del caption, num_steps

        if self._model_dir is None or self._config is None or self._model is None:
            msg = "XTTS-v2 model is not loaded."
            raise RuntimeError(msg)

        if no_ref:
            msg = "XTTS-v2 does not support --no-ref. Provide --reference instead."
            raise ValueError(msg)

        if reference is None:
            msg = "XTTS-v2 requires --reference for speaker cloning."
            raise ValueError(msg)

        if seed is not None:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)

        output.parent.mkdir(parents=True, exist_ok=True)
        target_language = language or "en"

        try:
            gpt_cond_latent, speaker_embedding = self._model.get_conditioning_latents(
                audio_path=[str(reference)],
            )
            result = self._model.inference(
                text,
                target_language,
                gpt_cond_latent,
                speaker_embedding,
                temperature=float(self._config.temperature),
                top_p=float(self._config.top_p),
                top_k=int(self._config.top_k),
                repetition_penalty=float(self._config.repetition_penalty),
                length_penalty=float(self._config.length_penalty),
            )
        except Exception as exc:
            detail = str(exc).strip() or exc.__class__.__name__
            msg = f"XTTS-v2 inference failed: {detail}"
            raise RuntimeError(msg) from exc

        wav = result.get("wav")
        if wav is None:
            msg = "XTTS-v2 produced no waveform output."
            raise RuntimeError(msg)

        sf.write(str(output), wav, self._sample_rate)
        return output

    def unload(self) -> None:
        """Release local state."""
        self._model = None
        self._config = None
        self._model_dir = None
        self._config_path = None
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
        return self._sample_rate
