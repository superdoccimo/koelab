"""Persistent storage helpers for the WebUI."""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from koelab.config import get_data_dir

_LOCK = threading.RLock()
_MAX_HISTORY_ITEMS = 20
_MAX_REFERENCE_SLOTS = 3


def _webui_dir() -> Path:
    path = get_data_dir() / "webui"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reference_dir() -> Path:
    path = _webui_dir() / "references"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _reference_manifest_path() -> Path:
    return _webui_dir() / "references.json"


def _reference_slots_path() -> Path:
    return _webui_dir() / "reference_slots.json"


def _history_dir() -> Path:
    path = _webui_dir() / "history"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _history_manifest_path() -> Path:
    return _webui_dir() / "history.json"


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return data if isinstance(data, list) else []


def _save_manifest(path: Path, items: list[dict[str, Any]]) -> None:
    path.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")


def _now_iso() -> str:
    return datetime.now(UTC).isoformat()


def list_reference_entries() -> list[dict[str, Any]]:
    with _LOCK:
        items = _load_manifest(_reference_manifest_path())
    return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)


def get_reference_entry(reference_id: str) -> dict[str, Any] | None:
    for item in list_reference_entries():
        if item.get("id") == reference_id:
            return item
    return None


def get_reference_audio_path(reference_id: str) -> Path | None:
    item = get_reference_entry(reference_id)
    if item is None:
        return None
    path = _reference_dir() / item["filename"]
    return path if path.exists() else None


def save_reference_file(source_path: Path, *, name: str | None = None) -> dict[str, Any]:
    suffix = source_path.suffix or ".wav"
    entry_id = uuid.uuid4().hex[:12]
    filename = f"{entry_id}{suffix.lower()}"
    display_name = (name or source_path.stem or source_path.name).strip() or source_path.name
    dest = _reference_dir() / filename
    shutil.copy2(source_path, dest)

    entry = {
        "id": entry_id,
        "name": display_name,
        "filename": filename,
        "original_name": source_path.name,
        "created_at": _now_iso(),
    }

    with _LOCK:
        items = _load_manifest(_reference_manifest_path())
        items.insert(0, entry)
        _save_manifest(_reference_manifest_path(), items)

    return entry


def list_reference_slots() -> list[dict[str, Any]]:
    with _LOCK:
        raw_items = _load_manifest(_reference_slots_path())
        references = {item.get("id"): item for item in _load_manifest(_reference_manifest_path())}

    slots_by_index = {
        int(item["slot"]): item
        for item in raw_items
        if (
            isinstance(item, dict)
            and isinstance(item.get("slot"), int)
            and 1 <= int(item["slot"]) <= _MAX_REFERENCE_SLOTS
        )
    }

    slots = []
    for slot_index in range(1, _MAX_REFERENCE_SLOTS + 1):
        entry = slots_by_index.get(slot_index, {})
        reference_id = entry.get("reference_id")
        reference = references.get(reference_id) if isinstance(reference_id, str) else None
        slots.append(
            {
                "slot": slot_index,
                "label": f"Favorite {slot_index}",
                "reference_id": reference_id if reference else None,
                "reference_name": reference.get("name") if reference else None,
            }
        )
    return slots


def assign_reference_slot(slot_index: int, reference_id: str | None) -> dict[str, Any]:
    if slot_index < 1 or slot_index > _MAX_REFERENCE_SLOTS:
        msg = f"slot_index must be between 1 and {_MAX_REFERENCE_SLOTS}"
        raise ValueError(msg)

    normalized_reference_id = reference_id.strip() if isinstance(reference_id, str) else None
    if normalized_reference_id == "":
        normalized_reference_id = None

    with _LOCK:
        items = _load_manifest(_reference_slots_path())
        references = {item.get("id"): item for item in _load_manifest(_reference_manifest_path())}

        if normalized_reference_id is not None and normalized_reference_id not in references:
            msg = f"Unknown reference: {normalized_reference_id}"
            raise LookupError(msg)

        remaining = [
            item
            for item in items
            if isinstance(item, dict)
            and item.get("slot") != slot_index
            and item.get("reference_id") != normalized_reference_id
        ]
        if normalized_reference_id is not None:
            remaining.append({"slot": slot_index, "reference_id": normalized_reference_id})
        _save_manifest(_reference_slots_path(), remaining)

    return next(item for item in list_reference_slots() if item["slot"] == slot_index)


def delete_reference_entry(reference_id: str) -> bool:
    with _LOCK:
        items = _load_manifest(_reference_manifest_path())
        remaining = [item for item in items if item.get("id") != reference_id]
        removed = len(remaining) != len(items)
        if not removed:
            return False
        _save_manifest(_reference_manifest_path(), remaining)

        slot_items = _load_manifest(_reference_slots_path())
        slot_remaining = [item for item in slot_items if item.get("reference_id") != reference_id]
        if len(slot_remaining) != len(slot_items):
            _save_manifest(_reference_slots_path(), slot_remaining)

    audio_path = _reference_dir() / f"{reference_id}.wav"
    if audio_path.exists():
        audio_path.unlink(missing_ok=True)

    for path in _reference_dir().glob(f"{reference_id}.*"):
        path.unlink(missing_ok=True)
    return True


def list_history_entries() -> list[dict[str, Any]]:
    with _LOCK:
        items = _load_manifest(_history_manifest_path())
    return sorted(items, key=lambda item: item.get("created_at", ""), reverse=True)


def get_history_entry(history_id: str) -> dict[str, Any] | None:
    for item in list_history_entries():
        if item.get("id") == history_id:
            return item
    return None


def get_history_audio_path(history_id: str) -> Path | None:
    item = get_history_entry(history_id)
    if item is None:
        return None
    path = _history_dir() / item["filename"]
    return path if path.exists() else None


def add_history_entry(
    output_path: Path,
    *,
    model: str,
    source_name: str,
    reference_label: str,
    steps: int,
    similarity: float | None,
    length_adjust: float | None,
    device: str,
    reference_id: str | None = None,
    task_type: str = "voice-conversion",
    text: str | None = None,
    language: str | None = None,
    caption: str | None = None,
    no_ref: bool = False,
) -> dict[str, Any]:
    suffix = output_path.suffix or ".wav"
    entry_id = uuid.uuid4().hex[:12]
    filename = f"{entry_id}{suffix.lower()}"
    dest = _history_dir() / filename
    shutil.copy2(output_path, dest)

    entry = {
        "id": entry_id,
        "filename": filename,
        "created_at": _now_iso(),
        "model": model,
        "task_type": task_type,
        "source_name": source_name,
        "text": text,
        "reference_label": reference_label,
        "reference_id": reference_id,
        "steps": steps,
        "similarity": similarity,
        "length_adjust": length_adjust,
        "device": device,
        "language": language,
        "caption": caption,
        "no_ref": no_ref,
    }

    with _LOCK:
        items = _load_manifest(_history_manifest_path())
        items.insert(0, entry)
        while len(items) > _MAX_HISTORY_ITEMS:
            old = items.pop()
            old_path = _history_dir() / old["filename"]
            old_path.unlink(missing_ok=True)
        _save_manifest(_history_manifest_path(), items)

    return entry


def delete_history_entry(history_id: str) -> bool:
    with _LOCK:
        items = _load_manifest(_history_manifest_path())
        remaining = [item for item in items if item.get("id") != history_id]
        removed_items = [item for item in items if item.get("id") == history_id]
        if not removed_items:
            return False
        _save_manifest(_history_manifest_path(), remaining)

    for item in removed_items:
        (_history_dir() / item["filename"]).unlink(missing_ok=True)
    return True
