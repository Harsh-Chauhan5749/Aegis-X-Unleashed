import asyncio
import json
import os
import pathlib
import shutil
import threading
import uuid
import warnings
from pathlib import Path

if os.name == 'nt':
    pathlib.PosixPath = pathlib.WindowsPath
warnings.filterwarnings("ignore", category=FutureWarning, module="torch")

from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from core.agent import ForensicAgent
from core.config import AegisXConfig
from core.tools.registry import get_registry
from utils.logger import setup_logger
from utils.ollama_client import OllamaClient
from utils.preprocessing import Preprocessor

logger = setup_logger(__name__)

app = FastAPI(title="AegisX Web Interface")

# Initialize config, preprocessor, and registry once
config = AegisXConfig()
preprocessor = Preprocessor(config)
registry = get_registry()
_preprocess_lock = threading.Lock()

UPLOAD_DIR = Path("downloads/web_uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".mp4", ".webm", ".mov", ".avi", ".mkv"}


def _parse_bool_env(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@app.get("/health")
async def health_check():
    """Health and readiness endpoint for deployment probes."""
    report = registry.get_health_report()
    ollama_ok = False
    try:
        async with OllamaClient(config.agent) as client:
            ollama_ok = await client.check_health()
    except Exception:
        ollama_ok = False

    return {
        "status": "ok",
        "active_tools": report["active_count"],
        "failed_tools": report["failed_count"],
        "ollama_endpoint": config.agent.ollama_endpoint,
        "ollama_model": config.agent.ollama_model_name,
        "ollama_ready": ollama_ok,
    }


@app.post("/api/analyze")
async def analyze_media(file: UploadFile = File(...)):
    original_name = Path(file.filename or "upload.bin").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        return JSONResponse(
            status_code=400,
            content={"error": f"Unsupported file type '{suffix}'.", "success": False},
        )

    temp_name = f"{uuid.uuid4().hex}_{original_name}"
    file_path = UPLOAD_DIR / temp_name

    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        if file_path.stat().st_size == 0:
            file_path.unlink(missing_ok=True)
            return JSONResponse(
                status_code=400,
                content={"error": "Uploaded file is empty.", "success": False},
            )
    except Exception as e:
        file_path.unlink(missing_ok=True)
        return JSONResponse(status_code=500, content={"error": str(e), "success": False})

    include_llm = _parse_bool_env("AEGISX_INCLUDE_LLM", True)
    loop = asyncio.get_running_loop()
    event_queue: asyncio.Queue = asyncio.Queue()

    def _run_pipeline():
        try:
            # MediaPipe FaceLandmarker + SortTracker instance is shared, so serialize preprocessing
            with _preprocess_lock:
                prep_result = preprocessor.process_media(file_path)

            loop.call_soon_threadsafe(
                event_queue.put_nowait,
                {"event_type": "init", "faces_detected": len(prep_result.tracked_faces)},
            )

            agent = ForensicAgent(config)
            for event in agent.analyze(prep_result, media_path=str(file_path), include_llm=include_llm):
                payload = {
                    "event_type": event.event_type,
                    "tool_name": event.tool_name,
                    "data": event.data,
                }
                loop.call_soon_threadsafe(event_queue.put_nowait, payload)
        except Exception as exc:
            logger.error(f"Pipeline execution error: {exc}", exc_info=True)
            loop.call_soon_threadsafe(
                event_queue.put_nowait,
                {"event_type": "error", "tool_name": None, "data": {"error": str(exc)}},
            )
        finally:
            try:
                file_path.unlink(missing_ok=True)
            except Exception:
                pass
            loop.call_soon_threadsafe(event_queue.put_nowait, None)

    threading.Thread(target=_run_pipeline, daemon=True).start()

    async def event_generator():
        while True:
            item = await event_queue.get()
            if item is None:
                break
            yield f"data: {json.dumps(item)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.middleware("http")
async def add_no_cache_header(request: Request, call_next):
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.endswith((".html", ".css", ".js")):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


# Mount frontend
app.mount("/", StaticFiles(directory="web", html=True), name="web")


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("AEGISX_HOST", "0.0.0.0")
    port = int(os.getenv("PORT") or os.getenv("AEGISX_PORT") or "8000")
    reload_enabled = _parse_bool_env("AEGISX_RELOAD", False)

    uvicorn.run(
        "run_web:app",
        host=host,
        port=port,
        reload=reload_enabled,
        reload_includes=["*.html", "*.css", "*.js"] if reload_enabled else None,
    )
