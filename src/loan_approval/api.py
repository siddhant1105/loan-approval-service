"""FastAPI inference service.

Loads the versioned model artifact once at startup and serves validated
predictions. Run locally:

    uvicorn loan_approval.api:app --port 8000
"""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from loan_approval.schema import ALL_FEATURES, LoanApplication, PredictionResponse

ARTIFACT_DIR = Path(os.environ.get("MODEL_DIR", "artifacts"))
_state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = ARTIFACT_DIR / "model.joblib"
    if not model_path.exists():
        raise RuntimeError(
            f"No model at {model_path}. Run `python -m loan_approval.train` first."
        )
    _state["model"] = joblib.load(model_path)
    _state["manifest"] = json.loads((ARTIFACT_DIR / "manifest.json").read_text())
    yield
    _state.clear()


app = FastAPI(title="Loan Approval Service", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_sha256": _state["manifest"]["model_sha256"]}


@app.get("/model")
def model_info() -> dict:
    """Model card: training metadata and evaluation metrics."""
    return _state["manifest"]


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication) -> PredictionResponse:
    row = pd.DataFrame([application.model_dump()])[ALL_FEATURES]
    try:
        probability = float(_state["model"].predict_proba(row)[0, 1])
    except Exception as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    return PredictionResponse(
        approved=probability >= 0.5,
        approval_probability=round(probability, 4),
        model_version=_state["manifest"]["model_sha256"],
    )
