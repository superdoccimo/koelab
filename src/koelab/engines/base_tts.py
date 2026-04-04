"""Base engine interface for text-to-speech."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class BaseTTSEngine(ABC):
    """Abstract base class for text-to-speech engines."""

    @abstractmethod
    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load model weights from the given directory."""

    @abstractmethod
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
        """Synthesize speech from text.

        Args:
            text: Text to synthesize.
            output: Path to save synthesized audio.
            reference: Optional reference audio for speaker conditioning.
            language: Optional target language code for multilingual engines.
            caption: Optional style text for caption-enabled checkpoints.
            no_ref: Disable speaker reference conditioning.
            num_steps: Number of sampling steps.
            seed: Optional sampling seed.

        Returns:
            Path to the output file.
        """

    @abstractmethod
    def unload(self) -> None:
        """Unload model from memory."""

    @property
    @abstractmethod
    def is_loaded(self) -> bool:
        """Whether the model is currently loaded."""

    @property
    @abstractmethod
    def sample_rate(self) -> int:
        """Output sample rate of this engine."""
