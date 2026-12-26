"""Local API for inference and drift scoring. Run with python -m uvicorn inkshift.api:app."""

from contextlib import asynccontextmanager
from typing import Annotated

import numpy as np
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from .experiment import domain_auc, fit


Pixel = Annotated[float, Field(ge=0, le=16, allow_inf_nan=False, strict=True)]
Digit = Annotated[list[Pixel], Field(min_length=64, max_length=64)]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pixels: Digit


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    samples: list[Digit] = Field(min_length=25, max_length=1000)


@asynccontextmanager
async def lifespan(app):
    app.state.lab = fit()
    yield


app = FastAPI(title="InkShift", version="1.0.0", lifespan=lifespan)


@app.post("/predict")
def predict(body: PredictionRequest, request: Request):
    """Return a top prediction and a possibly empty set for one 8 by 8 sample."""
    lab = request.app.state.lab
    p = lab.classifier.predict_proba(np.asarray([body.pixels]) / 16.0)[0]
    return {
        "digit": int(p.argmax()),
        "confidence": float(p.max()),
        "prediction_set": np.flatnonzero(p >= lab.cutoff).tolist(),
    }


@app.post("/monitor")
def monitor(body: BatchRequest, request: Request):
    """Score an unlabeled batch. This endpoint cannot infer correctness."""
    lab = request.app.state.lab
    x = np.asarray(body.samples) / 16.0
    p = lab.classifier.predict_proba(x)
    return {
        "n": len(x),
        "domain_auc": domain_auc(lab.reference, x),
        "mean_confidence": float(p.max(axis=1).mean()),
        "mean_set_size": float((p >= lab.cutoff).sum(axis=1).mean()),
    }
