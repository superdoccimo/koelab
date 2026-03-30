"""Configuration and paths for koelab."""

from __future__ import annotations

from pathlib import Path

import platformdirs


def get_data_dir() -> Path:
    """Return the koelab data directory (~/.koelab)."""
    path = Path(platformdirs.user_data_dir("koelab", appauthor=False))
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_models_dir() -> Path:
    """Return the directory where models are stored."""
    path = get_data_dir() / "models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_cache_dir() -> Path:
    """Return the HuggingFace cache directory for koelab."""
    path = get_data_dir() / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


# Model registry: maps model names to their metadata
MODEL_REGISTRY: dict[str, dict] = {
    "seed-vc": {
        "name": "seed-vc",
        "description": "Seed-VC v2 voice conversion (Plachtaa)",
        "version": "v2",
        "hf_repo": "Plachta/Seed-VC",
        "files": [
            {"src": "v2/cfm_small.pth", "desc": "CFM checkpoint"},
            {"src": "v2/ar_base.pth", "desc": "AR checkpoint"},
        ],
        "aux_repos": [
            {"repo": "Plachta/ASTRAL-quantization", "file": "bsq32/bsq32_light.pth"},
            {"repo": "Plachta/ASTRAL-quantization", "file": "bsq2048/bsq2048_light.pth"},
            {"repo": "funasr/campplus", "file": "campplus_cn_common.bin"},
        ],
        "engine": "seed_vc",
        "sample_rate": 22050,
        "input_format": "wav/mp3/flac (any librosa-compatible)",
        "output_format": "wav mono float32",
    },
    "seed-vc-v1": {
        "name": "seed-vc-v1",
        "description": "Seed-VC v1 offline voice conversion",
        "version": "v1",
        "hf_repo": "Plachta/Seed-VC",
        "files": [
            {
                "src": "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
                "desc": "DiT checkpoint",
            },
            {
                "src": "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
                "desc": "Config",
            },
        ],
        "aux_repos": [
            {"repo": "funasr/campplus", "file": "campplus_cn_common.bin"},
        ],
        "engine": "seed_vc",
        "sample_rate": 22050,
        "input_format": "wav/mp3/flac",
        "output_format": "wav mono float32",
    },
}
