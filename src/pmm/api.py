"""HTTP API that serves a bundle: predictions, model metadata and an input drift check.

Every request is counted and timed for Prometheus at ``/metrics`` and written as one JSON log
line with a request ID. Logs and metrics carry no readings, only paths, status codes, timings and
counts, so nothing about a machine leaves the service through them.
"""

import contextlib
import json
import logging
import secrets
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response, Security
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    Info,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from pmm import drift
from pmm.bundle import Bundle, Metadata

LOG = logging.getLogger("pmm.api")

# 1,000 readings are about 150 KB and 10,000 about 1.5 MB, so 2 MiB leaves room for both.
MAX_BODY_BYTES = 2 * 1024 * 1024
API_KEY_HEADER = "X-API-Key"


class Reading(BaseModel):
    """One machine state. The bounds reject impossible values, not unusual ones."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["L", "M", "H"] = Field(description="Product quality variant: low, medium, high.")
    air_temp_k: float = Field(gt=200, lt=400)
    process_temp_k: float = Field(gt=200, lt=500)
    rotational_speed_rpm: float = Field(gt=0, lt=10_000)
    torque_nm: float = Field(ge=0, lt=500)
    tool_wear_min: float = Field(ge=0, lt=10_000)


class PredictIn(BaseModel):
    """Readings to score."""

    readings: list[Reading] = Field(min_length=1, max_length=1000)


class Prediction(BaseModel):
    """Failure probability and the decision at the model's threshold."""

    failure_probability: float
    failure: bool


class PredictOut(BaseModel):
    """Predictions in the order of the readings."""

    model_version: str
    threshold: float
    predictions: list[Prediction]


class DriftIn(BaseModel):
    """A batch of recent readings, at least ``drift.MIN_BATCH``, so noise alone does not warn."""

    readings: list[Reading] = Field(min_length=drift.MIN_BATCH, max_length=10_000)


class FeatureDriftOut(BaseModel):
    """PSI of one feature against the training data."""

    feature: str
    psi: float
    level: Literal["ok", "warn", "alert"]


class DriftOut(BaseModel):
    """PSI per feature, worst first, and whether any feature crossed the alert level."""

    alert: bool
    features: list[FeatureDriftOut]


class MetadataOut(BaseModel):
    """The served model."""

    name: str
    version: str
    run_id: str
    threshold: float
    test_metrics: dict[str, float]


def _frame(readings: list[Reading]) -> pd.DataFrame:
    return pd.DataFrame([r.model_dump() for r in readings])


class _BodyTooLargeError(Exception):
    """The request body went over the limit while it was being read."""


class BodyLimit:
    """Reject request bodies over ``limit`` bytes with 413, before they are parsed.

    The ``Content-Length`` header decides at once; a body without one (chunked) is counted as it
    arrives.
    """

    def __init__(self, app: ASGIApp, limit: int) -> None:
        self.app = app
        self.limit = limit

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on unless its body is over the limit."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        declared = dict(scope["headers"]).get(b"content-length", b"")
        if declared.isdigit() and int(declared) > self.limit:
            await self._reject(scope, receive, send)
            return

        received = 0
        started = False
        exceeded = False

        async def counted() -> Message:
            nonlocal received, exceeded
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.limit:
                    exceeded = True
                    raise _BodyTooLargeError
            return message

        async def tracked(message: Message) -> None:
            nonlocal started
            # The app may turn the aborted read into its own 400; that answer is dropped.
            if exceeded:
                return
            started = started or message["type"] == "http.response.start"
            await send(message)

        with contextlib.suppress(_BodyTooLargeError):
            await self.app(scope, counted, tracked)
        if exceeded and not started:
            await self._reject(scope, receive, send)

    async def _reject(self, scope: Scope, receive: Receive, send: Send) -> None:
        response = JSONResponse({"detail": f"Request body over {self.limit} bytes"}, 413)
        await response(scope, receive, send)


REQUEST_ID = "X-Request-ID"
# A client-supplied request ID is echoed only if it is short and plain, so it cannot inject
# anything into the logs.
_ID_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")

# Clients may send any token as the method, so the metrics name only the standard ones.
_METHODS = frozenset(
    {"GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH"}
)


class _Metrics:
    """Prometheus metrics of one app, in their own registry so that apps do not share them."""

    def __init__(self, meta: Metadata) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "pmm_requests",
            "HTTP requests by route and status code.",
            ["method", "route", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "pmm_request_duration_seconds",
            "Time to answer a request, by route.",
            ["route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
            registry=self.registry,
        )
        self.readings = Counter(
            "pmm_readings_scored", "Readings scored by /predict.", registry=self.registry
        )
        self.failures = Counter(
            "pmm_failures_predicted",
            "Readings above the threshold, i.e. predicted failures.",
            registry=self.registry,
        )
        self.psi = Gauge(
            "pmm_drift_psi",
            "PSI of each feature in the last /drift batch.",
            ["feature"],
            registry=self.registry,
        )
        Info("pmm_model", "The served model.", registry=self.registry).info(
            {"name": meta.name, "version": meta.version, "run_id": meta.run_id}
        )


def _request_id(request: Request) -> str:
    given = request.headers.get(REQUEST_ID, "")
    if 0 < len(given) <= 64 and set(given) <= _ID_CHARS:
        return given
    return uuid.uuid4().hex


def create_app(
    served: Bundle,
    api_key: str | None = None,
    max_body_bytes: int = MAX_BODY_BYTES,
) -> FastAPI:
    """The API for one loaded bundle.

    Args:
        served: The loaded model and its metadata.
        api_key: If set, ``/predict``, ``/drift``, ``/metadata``
            and ``/metrics`` need it in ``X-API-Key``.
            ``/health`` and ``/ready`` stay open for probes.
        max_body_bytes: Largest accepted request body.
    """
    app = FastAPI(title="Predictive maintenance", version=served.metadata.version)
    app.add_middleware(BodyLimit, limit=max_body_bytes)
    meta = served.metadata
    key_header = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)

    def require_key(supplied: str | None = Security(key_header)) -> None:
        # Constant-time comparison, so response timing does not leak the key.
        if api_key is not None and not (
            supplied is not None and secrets.compare_digest(supplied.encode(), api_key.encode())
        ):
            raise HTTPException(status_code=401, detail="Missing or wrong API key")

    protected = [Depends(require_key)]

    metrics = _Metrics(meta)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        request_id = _request_id(request)
        start = time.perf_counter()
        # An unhandled exception becomes a 500 outside this middleware, so it is recorded here.
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers[REQUEST_ID] = request_id
            return response
        finally:
            seconds = time.perf_counter() - start
            # The route template, not the raw path, so that unknown paths cannot inflate the labels.
            route = request.scope.get("route")
            template = getattr(route, "path", "unmatched")
            method = request.method if request.method in _METHODS else "other"
            metrics.requests.labels(method, template, str(status)).inc()
            metrics.latency.labels(template).observe(seconds)
            LOG.info(
                json.dumps(
                    {
                        "event": "request",
                        "request_id": request_id,
                        "method": request.method,
                        "route": template,
                        "status": status,
                        "duration_ms": round(seconds * 1000, 2),
                    }
                )
            )

    @app.get("/metrics", include_in_schema=False, dependencies=protected)
    def prometheus() -> Response:
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready")
    def ready() -> dict[str, str]:
        # Scores one invented reading, so a model that loaded but cannot predict is not ready.
        probe = _frame(
            [
                Reading(
                    type="M",
                    air_temp_k=300,
                    process_temp_k=310,
                    rotational_speed_rpm=1500,
                    torque_nm=40,
                    tool_wear_min=0,
                )
            ]
        )
        try:
            served.model.predict_proba(probe)
        except Exception:
            LOG.exception(json.dumps({"event": "not_ready"}))
            raise HTTPException(status_code=503, detail="Model not ready") from None
        return {"status": "ready"}

    @app.get("/metadata", dependencies=protected)
    def metadata() -> MetadataOut:
        return MetadataOut(
            name=meta.name,
            version=meta.version,
            run_id=meta.run_id,
            threshold=meta.threshold,
            test_metrics=meta.test_metrics,
        )

    @app.post("/predict", dependencies=protected)
    def predict(body: PredictIn) -> PredictOut:
        probability = served.model.predict_proba(_frame(body.readings))[:, 1]
        metrics.readings.inc(len(probability))
        metrics.failures.inc(int((probability >= meta.threshold).sum()))
        return PredictOut(
            model_version=meta.version,
            threshold=meta.threshold,
            predictions=[
                Prediction(
                    failure_probability=round(float(p), 6),
                    failure=bool(p >= meta.threshold),
                )
                for p in probability
            ],
        )

    @app.post("/drift", dependencies=protected)
    def check_drift(body: DriftIn) -> DriftOut:
        features = drift.report(meta.reference, _frame(body.readings))
        for f in features:
            metrics.psi.labels(f.feature).set(f.psi)
        return DriftOut(
            alert=any(f.level == "alert" for f in features),
            features=[
                FeatureDriftOut(feature=f.feature, psi=f.psi, level=f.level) for f in features
            ],
        )

    return app
