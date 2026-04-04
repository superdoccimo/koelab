"""Tests for Seed-VC helper behavior."""

import numpy as np

from koelab.engines.seed_vc import _normalize_audio_peak


def test_normalize_audio_peak_leaves_safe_audio_unchanged():
    audio = np.array([0.1, -0.4, 0.8], dtype=np.float32)

    normalized = _normalize_audio_peak(audio)

    assert np.allclose(normalized, audio)


def test_normalize_audio_peak_scales_down_clipping_audio():
    audio = np.array([0.2, -1.2, 1.1], dtype=np.float32)

    normalized = _normalize_audio_peak(audio)

    assert np.max(np.abs(normalized)) <= 0.999001
