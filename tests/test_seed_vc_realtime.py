"""Tests for real-time silence detection."""

import wave
from pathlib import Path

import numpy as np

from koelab.engines.seed_vc_realtime import RealtimeVC


def test_startup_silence_does_not_trigger_speech():
    rtvc = RealtimeVC(block_time=0.25)

    is_speech, _peak, start_threshold, _stop_threshold = rtvc._detect_speech(0.0002)

    assert is_speech is False
    assert start_threshold >= 0.001


def test_softer_speech_after_loud_block_stays_active():
    rtvc = RealtimeVC(block_time=0.25)

    for _ in range(4):
        rtvc._detect_speech(0.0002)

    loud_is_speech, *_ = rtvc._detect_speech(0.06)
    soft_is_speech, *_ = rtvc._detect_speech(0.02)

    assert loud_is_speech is True
    assert soft_is_speech is True


def test_silence_threshold_sets_absolute_floor():
    rtvc = RealtimeVC(block_time=0.25, silence_threshold=0.005)

    for _ in range(4):
        is_speech, _peak, start_threshold, stop_threshold = rtvc._detect_speech(0.002)
        assert is_speech is False
        assert start_threshold == 0.005
        assert stop_threshold == 0.004

    is_speech, *_ = rtvc._detect_speech(0.006)

    assert is_speech is True


def test_output_capture_writes_wav():
    output = Path("C:/youtube/koelab/.realtime_test_output.wav")
    output.unlink(missing_ok=True)

    rtvc = RealtimeVC(block_time=0.25, save_output=output)
    rtvc._samplerate = 22050
    rtvc._capture_output_chunk(np.zeros((2205, 1), dtype=np.float32))
    rtvc._capture_output_chunk(np.full((2205, 1), 0.5, dtype=np.float32))

    saved = rtvc.stop()

    assert saved == output
    assert output.exists()
    with wave.open(str(output), "rb") as wav_file:
        assert wav_file.getframerate() == 22050
        assert wav_file.getnchannels() == 1
        assert wav_file.getnframes() == 4410

    output.unlink(missing_ok=True)
