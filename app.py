import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from age_pipeline import MAX_UPLOAD_BYTES, AgeEstimator, FaceNotUsable, InvalidImage, decode_image

LOG = logging.getLogger("uvicorn.error")
BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(BASE_DIR / "age-trained.keras")))
IMAGE_MODE = os.getenv("AGE_IMAGE_MODE", "face").strip().lower()
if IMAGE_MODE == "face" and not any(key in os.environ for key in ("MODEL_PATH", "AGE_RUNTIME", "AGE_FACE_DETECTOR", "AGE_ENSEMBLE", "AGE_VIEWS")):
    MODEL_PATH = BASE_DIR / "models" / "mivolo-tuned.onnx"


@asynccontextmanager
async def lifespan(app: FastAPI):
    if IMAGE_MODE not in {"face", "full"}:
        raise RuntimeError("AGE_IMAGE_MODE must be face or full.")
    app.state.estimator = None
    app.state.model_status = "missing"
    if MODEL_PATH.is_file():
        try:
            if MODEL_PATH.suffix == ".onnx":
                from mivolo import MiVOLO
                app.state.estimator = await run_in_threadpool(MiVOLO, MODEL_PATH)
            else:
                app.state.estimator = await run_in_threadpool(AgeEstimator.load, MODEL_PATH, IMAGE_MODE)
        except Exception:
            app.state.model_status = "load_error"
            LOG.exception("Could not load the age model: %s", MODEL_PATH)
        else:
            app.state.model_status = "ready"
    else:
        LOG.warning("Model not found: %s. Set MODEL_PATH or restore the bundled model.", MODEL_PATH)
    yield
    app.state.estimator = None
    app.state.model_status = "unavailable"


app = FastAPI(title="Age Intelligence API - iWise London", version="3.1.0", lifespan=lifespan)
app.state.estimator = None
app.state.model_status = "unavailable"
origins = [item.strip() for item in os.getenv("ALLOWED_ORIGINS", "").split(",") if item.strip()]
if origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_ui():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health_check():
    estimator = app.state.estimator
    return {
        "status": "online",
        "model_loaded": estimator is not None,
        "model_status": app.state.model_status,
        "model_file": MODEL_PATH.name,
        "runtime": estimator.runtime if estimator is not None else None,
        "input_size": estimator.input_size if estimator is not None else None,
        "image_mode": estimator.mode if estimator is not None else IMAGE_MODE,
        "input_range": estimator.input_range if estimator is not None else None,
        "face_detector": estimator.detector_name if estimator is not None else None,
        "views": estimator.views if estimator is not None else None,
        "ensemble": estimator.candidate is not None if estimator is not None else False,
    }


@app.post("/predict")
async def predict_age(file: UploadFile = File(...)):
    estimator = app.state.estimator
    if estimator is None:
        detail = {
            "missing": "Age model file was not found. Check MODEL_PATH or restore the bundled model.",
            "load_error": "Age model could not be loaded. Check the server logs.",
        }.get(app.state.model_status, "Age model is not available.")
        raise HTTPException(503, detail)
    if file.content_type and not file.content_type.startswith("image/") and file.content_type != "application/octet-stream":
        raise HTTPException(415, "Please upload an image file.")
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "Image exceeds the 10 MB upload limit.")

    start = time.perf_counter()
    try:
        rgb = await run_in_threadpool(decode_image, contents)
        age = await run_in_threadpool(estimator.estimate, rgb)
    except InvalidImage as exc:
        raise HTTPException(400, str(exc)) from exc
    except FaceNotUsable as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        LOG.exception("Age inference failed")
        raise HTTPException(500, "Age inference failed. Check the server logs and model settings.") from exc

    return {
        "age": round(age, 1),
        "predicted_age": int(round(age)),
        "confidence": None,
        "inference_ms": round((time.perf_counter() - start) * 1000, 1),
        "image_mode": estimator.mode,
        "face_detector": estimator.detector_name,
        "views": estimator.views,
        "model_active": True,
    }
