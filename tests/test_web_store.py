"""Tests for WebUI persistent storage."""

import shutil
from pathlib import Path

from koelab import web_store


def test_reference_library_round_trip(monkeypatch):
    base = Path("C:/youtube/koelab/.web_store_test_ref")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("koelab.web_store.get_data_dir", lambda: base)
    source = base / "voice.m4a"
    source.write_bytes(b"ref")

    entry = web_store.save_reference_file(source, name="Claude")
    items = web_store.list_reference_entries()

    assert items[0]["id"] == entry["id"]
    assert items[0]["name"] == "Claude"
    assert web_store.get_reference_audio_path(entry["id"]) is not None

    assert web_store.delete_reference_entry(entry["id"]) is True
    assert web_store.get_reference_audio_path(entry["id"]) is None
    shutil.rmtree(base, ignore_errors=True)


def test_history_round_trip(monkeypatch):
    base = Path("C:/youtube/koelab/.web_store_test_history")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("koelab.web_store.get_data_dir", lambda: base)
    output = base / "output.wav"
    output.write_bytes(b"RIFF")

    entry = web_store.add_history_entry(
        output,
        model="seed-vc",
        source_name="source.wav",
        reference_label="Saved reference: abc123",
        reference_id="abc123",
        steps=25,
        similarity=0.7,
        length_adjust=1.0,
        device="cuda",
    )
    items = web_store.list_history_entries()

    assert items[0]["id"] == entry["id"]
    assert items[0]["model"] == "seed-vc"
    assert web_store.get_history_audio_path(entry["id"]) is not None

    assert web_store.delete_history_entry(entry["id"]) is True
    assert web_store.get_history_audio_path(entry["id"]) is None
    shutil.rmtree(base, ignore_errors=True)


def test_reference_slots_round_trip(monkeypatch):
    base = Path("C:/youtube/koelab/.web_store_test_slots")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("koelab.web_store.get_data_dir", lambda: base)
    first = base / "heroine.wav"
    second = base / "narrator.wav"
    first.write_bytes(b"one")
    second.write_bytes(b"two")

    entry1 = web_store.save_reference_file(first, name="Heroine")
    entry2 = web_store.save_reference_file(second, name="Narrator")

    slot1 = web_store.assign_reference_slot(1, entry1["id"])
    assert slot1["reference_id"] == entry1["id"]
    assert slot1["reference_name"] == "Heroine"

    web_store.assign_reference_slot(2, entry2["id"])
    slots = web_store.list_reference_slots()
    assert slots[0]["reference_id"] == entry1["id"]
    assert slots[1]["reference_id"] == entry2["id"]

    web_store.assign_reference_slot(1, entry2["id"])
    slots = web_store.list_reference_slots()
    assert slots[0]["reference_id"] == entry2["id"]
    assert slots[1]["reference_id"] is None

    assert web_store.delete_reference_entry(entry2["id"]) is True
    slots = web_store.list_reference_slots()
    assert slots[0]["reference_id"] is None

    shutil.rmtree(base, ignore_errors=True)


def test_tts_history_round_trip(monkeypatch):
    base = Path("C:/youtube/koelab/.web_store_test_tts_history")
    shutil.rmtree(base, ignore_errors=True)
    base.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("koelab.web_store.get_data_dir", lambda: base)
    output = base / "speech.wav"
    output.write_bytes(b"RIFF")

    entry = web_store.add_history_entry(
        output,
        model="irodori-tts",
        task_type="tts",
        source_name="Hello from text",
        text="Hello from text",
        reference_label="No reference",
        steps=40,
        similarity=None,
        length_adjust=None,
        device="cuda",
        language="en",
        caption="calm narrator",
        no_ref=True,
    )
    items = web_store.list_history_entries()

    assert items[0]["id"] == entry["id"]
    assert items[0]["task_type"] == "tts"
    assert items[0]["text"] == "Hello from text"
    assert items[0]["no_ref"] is True

    assert web_store.delete_history_entry(entry["id"]) is True
    assert web_store.get_history_audio_path(entry["id"]) is None
    shutil.rmtree(base, ignore_errors=True)
