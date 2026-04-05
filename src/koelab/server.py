"""koelab REST API server."""

from __future__ import annotations

import asyncio
import tempfile
import threading
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from fastapi import BackgroundTasks, FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from rich.console import Console

from koelab import __version__
from koelab.config import MODEL_REGISTRY
from koelab.engines.base import BaseEngine
from koelab.engines.base_tts import BaseTTSEngine
from koelab.registry import _load_manifest, get_model_info, pull, remove
from koelab.runner import _get_engine_class
from koelab.runtime_checks import runtime_status_for_engine
from koelab.web_store import (
    add_history_entry,
    assign_reference_slot,
    delete_history_entry,
    delete_reference_entry,
    get_history_audio_path,
    get_reference_audio_path,
    list_history_entries,
    list_reference_entries,
    list_reference_slots,
    save_reference_file,
)

_STATIC_DIR = Path(__file__).parent / "static"
console = Console()


@dataclass
class _CachedVoiceEngine:
    model_name: str
    device: str
    engine: BaseEngine
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class _CachedTTSEngine:
    model_name: str
    device: str
    engine: BaseTTSEngine
    lock: threading.Lock = field(default_factory=threading.Lock)


_ENGINE_CACHE: dict[tuple[str, str], _CachedVoiceEngine] = {}
_TTS_ENGINE_CACHE: dict[tuple[str, str], _CachedTTSEngine] = {}
_ENGINE_CACHE_LOCK = threading.RLock()


def _is_ignorable_windows_disconnect(context: dict) -> bool:
    exc = context.get("exception")
    if not isinstance(exc, ConnectionResetError):
        return False
    if getattr(exc, "winerror", None) != 10054:
        return False

    message = str(context.get("message", ""))
    return "_ProactorBasePipeTransport._call_connection_lost" in message


def _install_asyncio_exception_filter() -> tuple[asyncio.AbstractEventLoop, object | None]:
    loop = asyncio.get_running_loop()
    previous = loop.get_exception_handler()

    def _handler(inner_loop: asyncio.AbstractEventLoop, context: dict) -> None:
        if _is_ignorable_windows_disconnect(context):
            return
        if previous is not None:
            previous(inner_loop, context)
        else:
            inner_loop.default_exception_handler(context)

    loop.set_exception_handler(_handler)
    return loop, previous


@asynccontextmanager
async def lifespan(_app: FastAPI):
    loop, previous_handler = _install_asyncio_exception_filter()
    try:
        yield
    finally:
        loop.set_exception_handler(previous_handler)
        _clear_engine_cache()


app = FastAPI(
    title="koelab",
    description="Ollama for Voice — REST API for voice conversion models",
    version=__version__,
    lifespan=lifespan,
)


def _task_type_for(model_name: str, info: dict | None = None) -> str:
    if info and info.get("task_type"):
        return str(info["task_type"])
    meta = MODEL_REGISTRY.get(model_name, {})
    return str(meta.get("task_type", "voice-conversion"))


def _normalize_device(device: str | None) -> str:
    return device or "auto"


def _runtime_status_for_model(meta: dict) -> dict:
    engine_name = str(meta.get("engine", ""))
    status = runtime_status_for_engine(engine_name)
    if status is None:
        return {
            "runtime_ready": True,
            "missing_dependencies": [],
            "install_hint": None,
        }
    return status.to_dict()


def _load_cached_voice_engine(model_name: str, device: str) -> _CachedVoiceEngine:
    info = get_model_info(model_name)
    if info is None:
        msg = f"Model '{model_name}' is not installed. Run pull first."
        raise LookupError(msg)

    if _task_type_for(model_name, info) != "voice-conversion":
        msg = f"Model '{model_name}' is not a voice conversion model."
        raise ValueError(msg)

    engine_name = info["engine"]
    model_dir = Path(info["path"])
    engine_cls = _get_engine_class(engine_name)
    engine = cast(BaseEngine, engine_cls())

    console.print(f"[dim]Loading {model_name} for API use...[/dim]")
    engine.load(model_dir, device=device)
    return _CachedVoiceEngine(model_name=model_name, device=device, engine=engine)


def _get_cached_voice_engine(model_name: str, device: str | None) -> _CachedVoiceEngine:
    key = (model_name, _normalize_device(device))
    with _ENGINE_CACHE_LOCK:
        entry = _ENGINE_CACHE.get(key)
        if entry is not None and entry.engine.is_loaded:
            return entry
        if entry is not None:
            _ENGINE_CACHE.pop(key, None)
        entry = _load_cached_voice_engine(model_name, key[1])
        _ENGINE_CACHE[key] = entry
        return entry


def _load_cached_tts_engine(model_name: str, device: str) -> _CachedTTSEngine:
    info = get_model_info(model_name)
    if info is None:
        msg = f"Model '{model_name}' is not installed. Run pull first."
        raise LookupError(msg)

    if _task_type_for(model_name, info) != "tts":
        msg = f"Model '{model_name}' is not a TTS model."
        raise ValueError(msg)

    engine_name = info["engine"]
    model_dir = Path(info["path"])
    engine_cls = _get_engine_class(engine_name)
    engine = cast(BaseTTSEngine, engine_cls())

    console.print(f"[dim]Loading {model_name} for API use...[/dim]")
    engine.load(model_dir, device=device)
    return _CachedTTSEngine(model_name=model_name, device=device, engine=engine)


def _get_cached_tts_engine(model_name: str, device: str | None) -> _CachedTTSEngine:
    key = (model_name, _normalize_device(device))
    with _ENGINE_CACHE_LOCK:
        entry = _TTS_ENGINE_CACHE.get(key)
        if entry is not None and entry.engine.is_loaded:
            return entry
        if entry is not None:
            _TTS_ENGINE_CACHE.pop(key, None)
        entry = _load_cached_tts_engine(model_name, key[1])
        _TTS_ENGINE_CACHE[key] = entry
        return entry


def _evict_cached_entry(key: tuple[str, str], entry: _CachedVoiceEngine) -> None:
    with _ENGINE_CACHE_LOCK:
        if _ENGINE_CACHE.get(key) is entry:
            _ENGINE_CACHE.pop(key, None)
    entry.engine.unload()


def _evict_cached_model(model_name: str) -> None:
    with _ENGINE_CACHE_LOCK:
        matches = [(key, entry) for key, entry in _ENGINE_CACHE.items() if key[0] == model_name]
        tts_matches = [
            (key, entry) for key, entry in _TTS_ENGINE_CACHE.items() if key[0] == model_name
        ]
    for key, entry in matches:
        _evict_cached_entry(key, entry)
    for key, entry in tts_matches:
        with _ENGINE_CACHE_LOCK:
            if _TTS_ENGINE_CACHE.get(key) is entry:
                _TTS_ENGINE_CACHE.pop(key, None)
        entry.engine.unload()


def _clear_engine_cache() -> None:
    with _ENGINE_CACHE_LOCK:
        entries = list(_ENGINE_CACHE.items())
        tts_entries = list(_TTS_ENGINE_CACHE.items())
        _ENGINE_CACHE.clear()
        _TTS_ENGINE_CACHE.clear()
    for _key, entry in entries:
        entry.engine.unload()
    for _key, entry in tts_entries:
        entry.engine.unload()


@app.get("/", response_class=HTMLResponse)
def webui():
    """Serve the WebUI."""
    return (_STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/tts", response_class=HTMLResponse)
def tts_webui():
    """Serve the TTS WebUI."""
    return (_STATIC_DIR / "tts.html").read_text(encoding="utf-8")


@app.get("/api/health")
def health():
    """Health check."""
    return {"status": "ok", "version": __version__}


@app.get("/api/models")
def list_models():
    """List available and installed models."""
    manifest = _load_manifest()
    models = []
    for name, meta in MODEL_REGISTRY.items():
        installed = name in manifest
        runtime = _runtime_status_for_model(meta)
        models.append(
            {
                "name": name,
                "description": meta["description"],
                "version": meta["version"],
                "task_type": meta.get("task_type", "voice-conversion"),
                "sample_rate": meta["sample_rate"],
                "installed": installed,
                **runtime,
            }
        )
    return {"models": models}


def _reference_payload(item: dict) -> dict:
    return {
        **item,
        "audio_url": f"/api/references/{item['id']}/audio",
    }


def _reference_slot_payload(item: dict) -> dict:
    payload = dict(item)
    if item.get("reference_id"):
        payload["audio_url"] = f"/api/references/{item['reference_id']}/audio"
    return payload


def _history_payload(item: dict) -> dict:
    return {
        **item,
        "audio_url": f"/api/history/{item['id']}/audio",
    }


@app.get("/api/references")
def list_references():
    """List saved reference voices."""
    return {"items": [_reference_payload(item) for item in list_reference_entries()]}


@app.get("/api/reference-slots")
def list_reference_slots_api():
    """List favorite saved reference slots."""
    return {"items": [_reference_slot_payload(item) for item in list_reference_slots()]}


@app.post("/api/references")
def save_reference(
    reference: UploadFile = File(...),
    name: str | None = Form(default=None),
):
    """Save an uploaded reference voice for reuse."""
    tmp_dir = tempfile.mkdtemp()
    tmp = Path(tmp_dir)
    source_path = tmp / (reference.filename or "reference.wav")
    try:
        with open(source_path, "wb") as f:
            f.write(reference.file.read())
        entry = save_reference_file(source_path, name=name)
        return _reference_payload(entry)
    finally:
        _cleanup(tmp_dir)


@app.put("/api/reference-slots/{slot_index}")
def update_reference_slot(slot_index: int, reference_id: str | None = Form(default=None)):
    """Assign a saved reference to a favorite slot."""
    try:
        item = assign_reference_slot(slot_index, reference_id)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except LookupError as exc:
        return JSONResponse(status_code=404, content={"error": str(exc)})
    return _reference_slot_payload(item)


@app.delete("/api/reference-slots/{slot_index}")
def clear_reference_slot(slot_index: int):
    """Clear a favorite reference slot."""
    try:
        item = assign_reference_slot(slot_index, None)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})
    return _reference_slot_payload(item)


@app.get("/api/references/{reference_id}/audio")
def get_reference_audio(reference_id: str):
    """Return a saved reference audio file."""
    path = get_reference_audio_path(reference_id)
    if path is None:
        return JSONResponse(status_code=404, content={"error": "Reference not found"})
    return FileResponse(path=str(path), media_type="audio/wav", filename=path.name)


@app.delete("/api/references/{reference_id}")
def remove_reference(reference_id: str):
    """Delete a saved reference voice."""
    if not delete_reference_entry(reference_id):
        return JSONResponse(status_code=404, content={"error": "Reference not found"})
    return {"status": "ok", "reference_id": reference_id}


@app.get("/api/history")
def list_history():
    """List recent conversion jobs."""
    return {"items": [_history_payload(item) for item in list_history_entries()]}


@app.get("/api/history/{history_id}/audio")
def get_history_audio(history_id: str):
    """Return a saved conversion result."""
    path = get_history_audio_path(history_id)
    if path is None:
        return JSONResponse(status_code=404, content={"error": "History item not found"})
    return FileResponse(path=str(path), media_type="audio/wav", filename=path.name)


@app.delete("/api/history/{history_id}")
def remove_history(history_id: str):
    """Delete a conversion history item."""
    if not delete_history_entry(history_id):
        return JSONResponse(status_code=404, content={"error": "History item not found"})
    return {"status": "ok", "history_id": history_id}


@app.post("/api/pull")
def pull_model(model: str = Form(...)):
    """Download a model."""
    if model not in MODEL_REGISTRY:
        return JSONResponse(
            status_code=404,
            content={"error": f"Unknown model: {model}"},
        )
    success = pull(model)
    if not success:
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to pull {model}"},
        )
    return {"status": "ok", "model": model}


@app.delete("/api/models/{name}")
def delete_model(name: str):
    """Remove an installed model."""
    if get_model_info(name) is None:
        return JSONResponse(
            status_code=404,
            content={"error": f"Model '{name}' is not installed"},
        )
    _evict_cached_model(name)
    success = remove(name)
    if not success:
        return JSONResponse(
            status_code=500,
            content={"error": f"Failed to remove {name}"},
        )
    return {"status": "ok", "model": name}


def _cleanup(path: str) -> None:
    """Remove temporary directory after response is sent."""
    import shutil

    try:
        shutil.rmtree(path, ignore_errors=True)
    except Exception:
        pass


@app.post("/api/convert")
def convert_voice(
    background_tasks: BackgroundTasks,
    source: UploadFile = File(...),
    reference: UploadFile | None = File(default=None),
    reference_id: str | None = Form(default=None),
    model: str = Form(default="seed-vc"),
    steps: int = Form(default=25),
    similarity: float = Form(default=0.7),
    length_adjust: float = Form(default=1.0),
    device: str = Form(default="auto"),
):
    """Convert voice using a model.

    Upload source and reference audio files, receive converted audio.
    """
    if get_model_info(model) is None:
        return JSONResponse(
            status_code=404,
            content={"error": f"Model '{model}' is not installed. Run pull first."},
        )

    tmp_dir = tempfile.mkdtemp()
    tmp = Path(tmp_dir)

    # Save uploaded files
    source_path = tmp / f"source_{source.filename}"
    with open(source_path, "wb") as f:
        f.write(source.file.read())

    ref_path: Path | None = None
    reference_label: str
    history_reference_id: str | None = None
    if reference is not None and reference.filename:
        ref_path = tmp / f"ref_{reference.filename}"
        with open(ref_path, "wb") as f:
            f.write(reference.file.read())
        reference_label = reference.filename
    elif reference_id:
        ref_path = get_reference_audio_path(reference_id)
        if ref_path is None:
            _cleanup(tmp_dir)
            return JSONResponse(status_code=404, content={"error": "Saved reference not found"})
        reference_label = f"Saved reference: {reference_id}"
        history_reference_id = reference_id
    else:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=400, content={"error": "Reference audio is required"})

    output_path = tmp / "output.wav"

    try:
        entry = _get_cached_voice_engine(model, device)
        with entry.lock:
            entry.engine.convert(
                source=source_path,
                reference=cast(Path, ref_path),
                output=output_path,
                diffusion_steps=steps,
                length_adjust=length_adjust,
                similarity=similarity,
            )
        add_history_entry(
            output_path,
            model=model,
            source_name=source.filename or source_path.name,
            reference_label=reference_label,
            reference_id=history_reference_id,
            steps=steps,
            similarity=similarity,
            length_adjust=length_adjust,
            device=device,
            task_type="voice-conversion",
        )
    except LookupError as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except Exception as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=500, content={"error": str(exc)})

    # Clean up temp dir after response is sent
    background_tasks.add_task(_cleanup, tmp_dir)

    return FileResponse(
        path=str(output_path),
        media_type="audio/wav",
        filename="converted.wav",
    )


@app.post("/api/speak")
def synthesize_speech(
    background_tasks: BackgroundTasks,
    text: str = Form(...),
    reference: UploadFile | None = File(default=None),
    reference_id: str | None = Form(default=None),
    model: str = Form(default="irodori-tts"),
    language: str | None = Form(default=None),
    caption: str | None = Form(default=None),
    no_ref: bool = Form(default=False),
    steps: int = Form(default=40),
    seed: int | None = Form(default=None),
    device: str = Form(default="auto"),
):
    """Synthesize speech from text using a TTS model."""
    text = text.strip()
    if not text:
        return JSONResponse(status_code=400, content={"error": "Text is required"})

    info = get_model_info(model)
    if info is None:
        return JSONResponse(
            status_code=404,
            content={"error": f"Model '{model}' is not installed. Run pull first."},
        )

    if _task_type_for(model, info) != "tts":
        return JSONResponse(
            status_code=400,
            content={"error": f"Model '{model}' is not a TTS model"},
        )

    if no_ref and (reference_id or (reference is not None and reference.filename)):
        return JSONResponse(
            status_code=400,
            content={"error": "reference and no_ref cannot be used together"},
        )

    tmp_dir = tempfile.mkdtemp()
    tmp = Path(tmp_dir)

    ref_path: Path | None = None
    reference_label = "No reference"
    history_reference_id: str | None = None
    if reference is not None and reference.filename:
        ref_path = tmp / f"ref_{reference.filename}"
        with open(ref_path, "wb") as f:
            f.write(reference.file.read())
        reference_label = reference.filename
    elif reference_id:
        ref_path = get_reference_audio_path(reference_id)
        if ref_path is None:
            _cleanup(tmp_dir)
            return JSONResponse(status_code=404, content={"error": "Saved reference not found"})
        reference_label = f"Saved reference: {reference_id}"
        history_reference_id = reference_id

    output_path = tmp / "speech.wav"

    try:
        entry = _get_cached_tts_engine(model, device)
        with entry.lock:
            entry.engine.synthesize(
                text=text,
                output=output_path,
                reference=ref_path,
                language=language,
                caption=caption,
                no_ref=no_ref,
                num_steps=steps,
                seed=seed,
            )
        add_history_entry(
            output_path,
            model=model,
            task_type="tts",
            source_name=text[:80],
            text=text,
            reference_label=reference_label,
            reference_id=history_reference_id,
            steps=steps,
            similarity=None,
            length_adjust=None,
            device=device,
            language=language,
            caption=caption,
            no_ref=no_ref,
        )
    except LookupError as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=404, content={"error": str(exc)})
    except ImportError as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=503, content={"error": str(exc)})
    except (FileNotFoundError, ValueError) as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=400, content={"error": str(exc)})
    except Exception as exc:
        _cleanup(tmp_dir)
        return JSONResponse(status_code=500, content={"error": str(exc)})

    background_tasks.add_task(_cleanup, tmp_dir)

    return FileResponse(
        path=str(output_path),
        media_type="audio/wav",
        filename="speech.wav",
    )
