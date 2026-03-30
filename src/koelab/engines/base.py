"""Base engine interface for voice conversion."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path


class BaseEngine(ABC):
    """Abstract base class for voice conversion engines."""

    @abstractmethod
    def load(self, model_dir: Path, device: str = "auto") -> None:
        """Load model weights from the given directory."""

    @abstractmethod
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
        """Convert voice from source using reference voice timbre.

        Args:
            source: Path to source audio file.
            reference: Path to reference voice audio file.
            output: Path to save converted audio.
            diffusion_steps: Number of diffusion steps (higher = better quality, slower).
            length_adjust: Length adjustment factor (1.0 = same length).
            similarity: Similarity/CFG rate (0.0 to 1.0).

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
