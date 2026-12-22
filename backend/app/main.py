"""KOLLYWOOD AI FastAPI application.

Run (from the project root):
    python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from app.schemas import (  # type: ignore[import-not-found]
        CustomGestureRequest,
        LandmarkFrame,
        LeaderboardSubmit,
        SampleBatchRequest,
    )
    from app.services import ModelNotReady, service  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows `python backend/app/main.py`
    from backend.app.schemas import (  # type: ignore[no-redef]
        CustomGestureRequest,
        LandmarkFrame,
        LeaderboardSubmit,
        SampleBatchRequest,
    )
    from backend.app.services import ModelNotReady, service  # type: ignore[no-redef]


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Create data folders early. The model itself is trained by ml/train_model.py
    # or by POST /api/train; the API stays up even when no model exists yet.
    yield


app = FastAPI(
    title="KOLLYWOOD AI API",
    version="1.0.0",
    description="Gesture recognition, dataset collection, training and leaderboard API.",
    lifespan=lifespan,
)

_default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:4173",
    "http://127.0.0.1:4173",
]
_extra_origins = [o.strip() for o in os.environ.get("KOLLYWOOD_CORS_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_default_origins + _extra_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _http_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ModelNotReady):
        return HTTPException(status_code=503, detail=str(exc))
    if isinstance(exc, ValueError):
        return HTTPException(status_code=400, detail=str(exc))
    if isinstance(exc, OSError):
        return HTTPException(status_code=503, detail="Storage is read-only on this deployment; write operations are unavailable.")
    return HTTPException(status_code=500, detail="Unexpected server error.")


@app.get("/")
def root() -> dict:
    return {
        "name": "KOLLYWOOD AI API",
        "docs": "/docs",
        "health": "/api/health",
        "frontend": "Start the Vite app on http://localhost:5173",
    }


@app.get("/api/health")
def health() -> dict:
    return service.health()


@app.get("/api/config")
def config() -> dict:
    try:
        return service.get_config_response()
    except Exception as exc:  # config file missing etc.
        raise _http_error(exc) from exc


@app.post("/api/predict")
def predict(frame: LandmarkFrame) -> dict:
    try:
        return service.predict(frame.model_dump())
    except Exception as exc:
        raise _http_error(exc) from exc


@app.post("/api/dataset/samples", status_code=201)
def add_samples(batch: SampleBatchRequest) -> dict:
    try:
        return service.add_samples(
            label=batch.label,
            frames=[s.model_dump() for s in batch.samples],
            session_id=batch.session_id,
            notes=batch.notes,
        )
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/dataset/stats")
def dataset_stats() -> dict:
    try:
        return service.dataset_stats()
    except Exception as exc:
        raise _http_error(exc) from exc


@app.post("/api/train")
def train() -> dict:
    try:
        return service.train()
    except Exception as exc:
        raise _http_error(exc) from exc


@app.post("/api/gestures/custom", status_code=201)
def add_custom_gesture(payload: CustomGestureRequest) -> dict:
    try:
        return service.add_custom_gesture(payload.model_dump())
    except Exception as exc:
        raise _http_error(exc) from exc


@app.get("/api/leaderboard")
def leaderboard(limit: int = Query(default=50, ge=1, le=100)) -> dict:
    try:
        return {"leaderboard": service.get_leaderboard(limit=limit)}
    except Exception as exc:
        raise _http_error(exc) from exc


@app.post("/api/leaderboard", status_code=201)
def submit_score(payload: LeaderboardSubmit) -> dict:
    try:
        return service.add_score(payload.model_dump())
    except Exception as exc:
        raise _http_error(exc) from exc


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=False)
