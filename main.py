"""FastAPI service.  Run:  uvicorn app.main:app   then open http://127.0.0.1:8000"""
import os, shutil, tempfile, traceback
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from app import pipeline, translate, asr, audio
from app.config import SUPPORTED, WHISPER_MODEL, MT_MODEL


@asynccontextmanager
async def lifespan(app):
    # Load models once at startup (main thread). Any crash now shows in this terminal.
    print("[startup] loading Whisper ...", flush=True)
    asr.get_model()
    try:
        print("[startup] loading translation model ...", flush=True)
        translate._load()
    except Exception as e:
        print("[startup] translation model NOT loaded:", repr(e), flush=True)
    print("[startup] ready.", flush=True)
    yield


app = FastAPI(title="BharatVoice", description="Speech-to-text and translation for Indian languages",
              lifespan=lifespan)


@app.exception_handler(Exception)
async def all_errors(request: Request, exc: Exception):
    tb = traceback.format_exc()
    print("[error]", tb, flush=True)
    return JSONResponse(status_code=500, content={"detail": f"{type(exc).__name__}: {exc}"})


def _save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        shutil.copyfileobj(file.file, f)
        path = f.name
    print(f"[upload] {file.filename} -> {path} ({os.path.getsize(path)} bytes)", flush=True)
    return path


@app.get("/health/live")
def live():
    return {"status": "ok", "whisper": WHISPER_MODEL, "mt": MT_MODEL, "languages": list(SUPPORTED)}


@app.post("/v1/asr/upload")
def asr_upload(file: UploadFile = File(...), lang: str | None = Form(None),
               translate_en: bool = Form(True), denoise: bool = Form(False)):
    path = _save_upload(file)
    try:
        res = pipeline.run(path, lang or None, do_translate=translate_en, denoise=denoise)
        print("[result] ok:", res["lang_detected"], res["total_seconds"], "s", flush=True)
        return res
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        try:
            os.remove(path)          # privacy: never keep user audio
        except OSError:
            pass


@app.post("/v1/lid/upload")
def lid_upload(file: UploadFile = File(...)):
    path = _save_upload(file)
    try:
        y = audio.load_audio(path)
        lang, conf = asr.detect_language(y)
        return {"lang_detected": lang, "confidence": round(conf, 3)}
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


class TranslateRequest(BaseModel):
    text: str
    src_lang: str            # whisper-style code: hi, bn, ur, pa


@app.post("/v1/translate")
def translate_text(r: TranslateRequest):
    if r.src_lang not in SUPPORTED:
        raise HTTPException(400, f"src_lang must be one of {list(SUPPORTED)}")
    if r.src_lang == "en":
        return {"translation_en": r.text}
    return {"translation_en": translate.to_english(r.text, SUPPORTED[r.src_lang])}


_frontend = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
app.mount("/", StaticFiles(directory=_frontend, html=True), name="frontend")
