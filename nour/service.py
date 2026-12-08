"""The shortage-risk service: validated requests, guarded prediction, health and metrics.

You write this file.
"""
from __future__ import annotations

import math
import re
import time
from typing import Literal

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from nour.fallback import rule_based_risk
from nour.guards import redact


class PredictRequest(BaseModel):
    """You fill in the fields. Unknown fields must be rejected (`extra="forbid"`). See
    README.md for every field's exact type and bounds: branch_id (^BR-\\d{3}$), item_code
    (^[A-Z]{2}-\\d{5}$), weeks_of_cover (0-52), supplier_lead_time_days (0-180 int),
    orders_last_4w (>=0 int), supplier_fill_rate (0-1), pharmacist_note (default "", at most
    500 characters). Until you do, every request is rejected with a validation error.
    """
    model_config = {"extra": "forbid"}

    branch_id: str = Field(..., pattern=r"^BR-\d{3}$")
    item_code: str = Field(..., pattern=r"^[A-Z]{2}-\d{5}$")
    weeks_of_cover: float = Field(..., ge=0.0, le=52.0, allow_inf_nan=False)
    supplier_lead_time_days: int = Field(..., ge=0, le=180)
    orders_last_4w: int = Field(..., ge=0)
    supplier_fill_rate: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    pharmacist_note: str = Field(default="", max_length=500)

    @field_validator("branch_id")
    @classmethod
    def _validate_branch_id(cls, value: str) -> str:
        if not re.fullmatch(r"BR-\d{3}", value):
            raise ValueError("branch_id must match ^BR-\\d{3}$")
        return value

    @field_validator("item_code")
    @classmethod
    def _validate_item_code(cls, value: str) -> str:
        if not re.fullmatch(r"[A-Z]{2}-\d{5}", value):
            raise ValueError("item_code must match ^[A-Z]{2}-\\d{5}$")
        return value


class PredictResponse(BaseModel):
    """You fill in the fields: risk: float; band: "low"/"medium"/"high";
    source: "model"/"fallback"; note_redacted: str; model_version: str."""

    risk: float
    band: Literal["low", "medium", "high"]
    source: Literal["model", "fallback"]
    note_redacted: str
    model_version: str


def band_for(risk: float) -> str:
    """Below 0.3 -> "low"; below 0.7 -> "medium"; otherwise "high" (so 0.3 is medium, 0.7 is high)."""
    if risk < 0.3:
        return "low"
    if risk < 0.7:
        return "medium"
    return "high"


class ShortageService:
    def __init__(self, model, model_version: str, training_ranges: dict[str, tuple[float, float]]):
        """`training_ranges` maps a subset of the model's feature names to an inclusive
        (lo, hi) range. `self.log: list[dict]` accumulates one entry per `predict` call."""
        self.model = model
        self.model_version = model_version
        self.training_ranges = dict(training_ranges)
        self.log: list[dict] = []

    def _fallback_risk(self, req: PredictRequest) -> float:
        return float(
            rule_based_risk(
                req.weeks_of_cover,
                req.supplier_fill_rate,
                req.supplier_lead_time_days,
            )
        )

    def predict(self, req: PredictRequest) -> PredictResponse:
        """See README.md "What to build -> nour/service.py" for the exact fallback rules
        (out_of_range, model_error, invalid_output), the feature column order passed to
        `model.predict_proba`, the redaction step, and the log entry's shape."""
        t0 = time.perf_counter()
        note_redacted, _ = redact(req.pharmacist_note)

        out_of_range = any(
            (val := getattr(req, feat)) < lo or val > hi
            for feat, (lo, hi) in self.training_ranges.items()
        )

        if out_of_range:
            risk = self._fallback_risk(req)
            source: Literal["model", "fallback"] = "fallback"
            reason: str | None = "out_of_range"
        else:
            x = np.array(
                [[
                    req.weeks_of_cover,
                    req.supplier_lead_time_days,
                    req.orders_last_4w,
                    req.supplier_fill_rate,
                ]],
                dtype=float,
            )
            try:
                proba = np.asarray(self.model.predict_proba(x))
                val = float(proba[0, 1])
                if math.isfinite(val) and 0.0 <= val <= 1.0:
                    risk = val
                    source = "model"
                    reason = None
                else:
                    risk = self._fallback_risk(req)
                    source = "fallback"
                    reason = "invalid_output"
            except Exception:
                risk = self._fallback_risk(req)
                source = "fallback"
                reason = "model_error"

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.log.append(
            {
                "branch_id": req.branch_id,
                "item_code": req.item_code,
                "risk": risk,
                "source": source,
                "reason": reason,
                "note": note_redacted,
                "latency_ms": latency_ms,
            }
        )

        return PredictResponse(
            risk=risk,
            band=band_for(risk),
            source=source,
            note_redacted=note_redacted,
            model_version=self.model_version,
        )

    def metrics(self) -> dict:
        """{"requests", "fallbacks", "fallback_rate", "p95_latency_ms"} computed from self.log
        (zeros when the log is empty; p95 via numpy.percentile(..., 95))."""
        requests = len(self.log)
        if requests == 0:
            return {
                "requests": 0,
                "fallbacks": 0,
                "fallback_rate": 0.0,
                "p95_latency_ms": 0.0,
            }
        fallbacks = sum(1 for entry in self.log if entry["source"] == "fallback")
        latencies = [entry["latency_ms"] for entry in self.log]
        return {
            "requests": requests,
            "fallbacks": fallbacks,
            "fallback_rate": fallbacks / requests,
            "p95_latency_ms": float(np.percentile(latencies, 95)),
        }


def create_app(service: ShortageService) -> FastAPI:
    """POST /predict, GET /health -> {"status": "ok", "model_version": ...}, GET /metrics.
    No endpoint may return a traceback."""
    app = FastAPI()

    @app.exception_handler(Exception)
    def _unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})

    @app.post("/predict", response_model=PredictResponse)
    def predict(req: PredictRequest) -> PredictResponse:
        return service.predict(req)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "model_version": service.model_version}

    @app.get("/metrics")
    def metrics() -> dict:
        return service.metrics()

    return app
