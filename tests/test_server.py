"""Tests for koelab REST API server helpers."""

from __future__ import annotations

import shutil
from io import BytesIO
from pathlib import Path

from fastapi import BackgroundTasks, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from koelab import server


class _FakeVoiceEngine:
    load_count = 0
    unload_count = 0
    convert_count = 0

    def __init__(self) -> None:
        self._loaded = False

    def load(self, model_dir: Path, device: str = "auto") -> None:
        type(self).load_count += 1
        self._loaded = True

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
        del source, reference, diffusion_steps, length_adjust, similarity
        type(self).convert_count += 1
        output.write_bytes(b"RIFF")
        return output

    def unload(self) -> None:
        type(self).unload_count += 1
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def sample_rate(self) -> int:
        return 22050


class _FakeTTSEngine:
    load_count = 0
    unload_count = 0
    synthesize_count = 0

    def __init__(self) -> None:
        self._loaded = False

    def load(self, model_dir: Path, device: str = "auto") -> None:
        del model_dir, device
        type(self).load_count += 1
        self._loaded = True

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
        del text, reference, language, caption, no_ref, num_steps, seed
        type(self).synthesize_count += 1
        output.write_bytes(b"RIFF")
        return output

    def unload(self) -> None:
        type(self).unload_count += 1
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def sample_rate(self) -> int:
        return 24000


def _reset_fake_engine() -> None:
    _FakeVoiceEngine.load_count = 0
    _FakeVoiceEngine.unload_count = 0
    _FakeVoiceEngine.convert_count = 0


def _reset_fake_tts_engine() -> None:
    _FakeTTSEngine.load_count = 0
    _FakeTTSEngine.unload_count = 0
    _FakeTTSEngine.synthesize_count = 0


def _mock_installed_model(_name: str) -> dict[str, str]:
    return {
        "engine": "seed_vc",
        "path": "C:/youtube/koelab/tests/fixtures/seed-vc",
        "task_type": "voice-conversion",
    }


def _mock_installed_tts_model(_name: str) -> dict[str, str]:
    return {
        "engine": "irodori_tts",
        "path": "C:/youtube/koelab/tests/fixtures/irodori-tts",
        "task_type": "tts",
    }


def _make_upload(filename: str, content: bytes = b"audio") -> UploadFile:
    return UploadFile(filename=filename, file=BytesIO(content))


def test_get_cached_voice_engine_reuses_loaded_model(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeVoiceEngine)

    first = server._get_cached_voice_engine("seed-vc", "cuda")
    second = server._get_cached_voice_engine("seed-vc", "cuda")

    assert first is second
    assert _FakeVoiceEngine.load_count == 1
    server._clear_engine_cache()


def test_evict_cached_model_unloads_engine(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeVoiceEngine)

    server._get_cached_voice_engine("seed-vc", "cuda")
    server._evict_cached_model("seed-vc")

    assert _FakeVoiceEngine.unload_count == 1
    assert not server._ENGINE_CACHE


def test_convert_voice_reuses_cached_engine(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeVoiceEngine)
    temp_dirs = [
        Path("C:/youtube/koelab/.server_test_convert_1"),
        Path("C:/youtube/koelab/.server_test_convert_2"),
    ]

    def _mkdtemp() -> str:
        path = temp_dirs.pop(0)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    monkeypatch.setattr(server.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(server, "add_history_entry", lambda *args, **kwargs: {"id": "history-1"})

    response1 = server.convert_voice(
        background_tasks=BackgroundTasks(),
        source=_make_upload("source1.wav"),
        reference=_make_upload("ref1.wav"),
        model="seed-vc",
        device="cuda",
    )
    response2 = server.convert_voice(
        background_tasks=BackgroundTasks(),
        source=_make_upload("source2.wav"),
        reference=_make_upload("ref2.wav"),
        model="seed-vc",
        device="cuda",
    )

    assert isinstance(response1, FileResponse)
    assert isinstance(response2, FileResponse)
    assert _FakeVoiceEngine.load_count == 1
    assert _FakeVoiceEngine.convert_count == 2

    server._cleanup(str(Path(response1.path).parent))
    server._cleanup(str(Path(response2.path).parent))
    server._clear_engine_cache()
    shutil.rmtree("C:/youtube/koelab/.server_test_convert_1", ignore_errors=True)
    shutil.rmtree("C:/youtube/koelab/.server_test_convert_2", ignore_errors=True)


def test_convert_voice_uses_saved_reference(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeVoiceEngine)
    temp_dir = Path("C:/youtube/koelab/.server_test_convert_saved_ref")
    ref_path = Path("C:/youtube/koelab/.server_test_saved_reference.wav")
    history_calls = []

    def _mkdtemp() -> str:
        temp_dir.mkdir(parents=True, exist_ok=True)
        return str(temp_dir)

    monkeypatch.setattr(server.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(server, "get_reference_audio_path", lambda _ref_id: ref_path)
    monkeypatch.setattr(
        server, "add_history_entry", lambda *args, **kwargs: history_calls.append(kwargs)
    )
    ref_path.write_bytes(b"ref")

    response = server.convert_voice(
        background_tasks=BackgroundTasks(),
        source=_make_upload("source.wav"),
        reference=None,
        reference_id="saved-1",
        model="seed-vc",
        device="cuda",
    )

    assert isinstance(response, FileResponse)
    assert _FakeVoiceEngine.load_count == 1
    assert _FakeVoiceEngine.convert_count == 1
    assert history_calls[0]["reference_id"] == "saved-1"

    server._cleanup(str(Path(response.path).parent))
    server._clear_engine_cache()
    shutil.rmtree(temp_dir, ignore_errors=True)
    ref_path.unlink(missing_ok=True)


def test_list_reference_slots_api_includes_audio_url(monkeypatch):
    monkeypatch.setattr(
        server,
        "list_reference_slots",
        lambda: [
            {
                "slot": 1,
                "label": "Favorite 1",
                "reference_id": "saved-1",
                "reference_name": "Heroine",
            },
            {"slot": 2, "label": "Favorite 2", "reference_id": None, "reference_name": None},
            {"slot": 3, "label": "Favorite 3", "reference_id": None, "reference_name": None},
        ],
    )

    payload = server.list_reference_slots_api()

    assert payload["items"][0]["audio_url"] == "/api/references/saved-1/audio"
    assert "audio_url" not in payload["items"][1]


def test_update_reference_slot_returns_payload(monkeypatch):
    monkeypatch.setattr(
        server,
        "assign_reference_slot",
        lambda slot, ref_id: {
            "slot": slot,
            "label": f"Favorite {slot}",
            "reference_id": ref_id,
            "reference_name": "Narrator",
        },
    )

    payload = server.update_reference_slot(2, "saved-2")

    assert payload["slot"] == 2
    assert payload["reference_id"] == "saved-2"
    assert payload["audio_url"] == "/api/references/saved-2/audio"


def test_tts_webui_contains_title():
    html = server.tts_webui()
    assert "Text-to-Speech Studio" in html


def test_get_cached_tts_engine_reuses_loaded_model(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_tts_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_tts_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeTTSEngine)

    first = server._get_cached_tts_engine("irodori-tts", "cuda")
    second = server._get_cached_tts_engine("irodori-tts", "cuda")

    assert first is second
    assert _FakeTTSEngine.load_count == 1
    server._clear_engine_cache()


def test_synthesize_speech_reuses_cached_engine(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_tts_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_tts_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeTTSEngine)
    temp_dirs = [
        Path("C:/youtube/koelab/.server_test_speak_1"),
        Path("C:/youtube/koelab/.server_test_speak_2"),
    ]

    def _mkdtemp() -> str:
        path = temp_dirs.pop(0)
        path.mkdir(parents=True, exist_ok=True)
        return str(path)

    history_calls = []
    monkeypatch.setattr(server.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(
        server, "add_history_entry", lambda *args, **kwargs: history_calls.append(kwargs)
    )

    response1 = server.synthesize_speech(
        background_tasks=BackgroundTasks(),
        text="Hello world",
        reference=None,
        reference_id=None,
        model="irodori-tts",
        language=None,
        caption=None,
        no_ref=True,
        steps=40,
        seed=None,
        device="cuda",
    )
    response2 = server.synthesize_speech(
        background_tasks=BackgroundTasks(),
        text="Hello again",
        reference=None,
        reference_id=None,
        model="irodori-tts",
        language=None,
        caption=None,
        no_ref=True,
        steps=40,
        seed=None,
        device="cuda",
    )

    assert isinstance(response1, FileResponse)
    assert isinstance(response2, FileResponse)
    assert _FakeTTSEngine.load_count == 1
    assert _FakeTTSEngine.synthesize_count == 2
    assert history_calls[0]["task_type"] == "tts"
    assert history_calls[0]["no_ref"] is True

    server._cleanup(str(Path(response1.path).parent))
    server._cleanup(str(Path(response2.path).parent))
    server._clear_engine_cache()
    shutil.rmtree("C:/youtube/koelab/.server_test_speak_1", ignore_errors=True)
    shutil.rmtree("C:/youtube/koelab/.server_test_speak_2", ignore_errors=True)


def test_synthesize_speech_uses_saved_reference(monkeypatch):
    server._clear_engine_cache()
    _reset_fake_tts_engine()
    monkeypatch.setattr(server, "get_model_info", _mock_installed_tts_model)
    monkeypatch.setattr(server, "_get_engine_class", lambda _engine: _FakeTTSEngine)
    temp_dir = Path("C:/youtube/koelab/.server_test_speak_saved_ref")
    ref_path = Path("C:/youtube/koelab/.server_test_tts_saved_reference.wav")
    history_calls = []

    def _mkdtemp() -> str:
        temp_dir.mkdir(parents=True, exist_ok=True)
        return str(temp_dir)

    monkeypatch.setattr(server.tempfile, "mkdtemp", _mkdtemp)
    monkeypatch.setattr(server, "get_reference_audio_path", lambda _ref_id: ref_path)
    monkeypatch.setattr(
        server, "add_history_entry", lambda *args, **kwargs: history_calls.append(kwargs)
    )
    ref_path.write_bytes(b"ref")

    response = server.synthesize_speech(
        background_tasks=BackgroundTasks(),
        text="Hello with reference",
        reference=None,
        reference_id="saved-tts-1",
        model="irodori-tts",
        language=None,
        caption=None,
        no_ref=False,
        steps=40,
        seed=None,
        device="cuda",
    )

    assert isinstance(response, FileResponse)
    assert _FakeTTSEngine.load_count == 1
    assert _FakeTTSEngine.synthesize_count == 1
    assert history_calls[0]["reference_id"] == "saved-tts-1"

    server._cleanup(str(Path(response.path).parent))
    server._clear_engine_cache()
    shutil.rmtree(temp_dir, ignore_errors=True)
    ref_path.unlink(missing_ok=True)


def test_synthesize_speech_missing_dependencies_returns_503(monkeypatch):
    monkeypatch.setattr(server, "get_model_info", _mock_installed_tts_model)
    monkeypatch.setattr(
        server,
        "_get_cached_tts_engine",
        lambda model, device: (_ for _ in ()).throw(
            ImportError(
                "Missing dependencies: sentencepiece. Install with: pip install koelab[irodori]"
            )
        ),
    )

    response = server.synthesize_speech(
        background_tasks=BackgroundTasks(),
        text="Hello world",
        reference=None,
        reference_id=None,
        model="irodori-tts",
        language=None,
        caption=None,
        no_ref=True,
        steps=40,
        seed=None,
        device="cuda",
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 503


def test_is_ignorable_windows_disconnect_matches_proactor_reset():
    exc = ConnectionResetError(10054, "reset by peer")
    exc.winerror = 10054

    assert server._is_ignorable_windows_disconnect(
        {
            "message": "Exception in callback _ProactorBasePipeTransport._call_connection_lost()",
            "exception": exc,
        }
    )


def test_is_ignorable_windows_disconnect_rejects_other_errors():
    exc = ConnectionResetError(10054, "reset by peer")
    exc.winerror = 10054

    assert not server._is_ignorable_windows_disconnect(
        {
            "message": "Exception in callback something_else()",
            "exception": exc,
        }
    )
