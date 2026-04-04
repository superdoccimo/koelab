"""Runtime dependency diagnostics for optional engines."""

from __future__ import annotations

import importlib.metadata as importlib_metadata
import importlib.util
import shutil
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeStatus:
    runtime_ready: bool
    missing_dependencies: list[str]
    install_hint: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "runtime_ready": self.runtime_ready,
            "missing_dependencies": self.missing_dependencies,
            "install_hint": self.install_hint,
        }


def _parse_major_minor(version: str) -> tuple[int, int]:
    parts: list[int] = []
    for token in version.split("."):
        digits = ""
        for ch in token:
            if ch.isdigit():
                digits += ch
            else:
                break
        parts.append(int(digits or "0"))
        if len(parts) == 2:
            break
    while len(parts) < 2:
        parts.append(0)
    return parts[0], parts[1]


def transformers_version_supported(version: str) -> bool:
    major, minor = _parse_major_minor(version)
    return major < 5 and (major, minor) >= (4, 57)


def _module_exists(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _local_or_published_hint(extra: str) -> str:
    return f'pip install -e ".[{extra}]" (or pip install "koelab[{extra}]" for a published package)'


def check_irodori_runtime() -> RuntimeStatus:
    missing = [
        mod
        for mod in [
            "torch",
            "torchaudio",
            "huggingface_hub",
            "safetensors",
            "soundfile",
            "sentencepiece",
            "transformers",
            "torchcodec",
            "dacvae",
        ]
        if not _module_exists(mod)
    ]
    if not missing:
        return RuntimeStatus(True, [], None)

    hint = (
        f"{_local_or_published_hint('irodori')}. "
        'If dacvae fails, run: pip install sentencepiece torchcodec ; '
        "pip install git+https://github.com/facebookresearch/dacvae"
    )
    return RuntimeStatus(False, missing, hint)


def check_xtts_runtime() -> RuntimeStatus:
    missing = [
        mod
        for mod in ["TTS", "torch", "transformers", "soundfile"]
        if not _module_exists(mod)
    ]
    if missing:
        return RuntimeStatus(False, missing, _local_or_published_hint("xtts"))

    issues: list[str] = []
    try:
        version = importlib_metadata.version("transformers")
    except importlib_metadata.PackageNotFoundError:
        issues.append("transformers")
    else:
        if not transformers_version_supported(version):
            issues.append(f"transformers=={version} (need >=4.57,<5)")

    if not issues:
        return RuntimeStatus(True, [], None)

    return RuntimeStatus(
        False,
        issues,
        'pip install "transformers>=4.57,<5" --upgrade',
    )


def runtime_status_for_engine(engine_name: str) -> RuntimeStatus | None:
    if engine_name == "irodori_tts":
        return check_irodori_runtime()
    if engine_name == "xtts_v2":
        return check_xtts_runtime()
    return None


def doctor_snapshot() -> dict[str, object]:
    python_version = ".".join(str(part) for part in sys.version_info[:3])
    return {
        "python": python_version,
        "ffmpeg": shutil.which("ffmpeg") is not None,
        "git": shutil.which("git") is not None,
        "irodori-tts": check_irodori_runtime().to_dict(),
        "xtts-v2": check_xtts_runtime().to_dict(),
    }
