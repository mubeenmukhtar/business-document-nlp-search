"""Hardened FastAPI service for support ticket classification and semantic search.

Provides strict Pydantic v2 validation, NaN/Infinity-safe HTTP 422 handling,
configurable CORS, HTTP 503 health degradation when artifacts are missing, and
serves the interactive web UI from static/index.html.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.search import DocumentIntelligenceEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
STATIC_INDEX = STATIC_DIR / "index.html"

logger = logging.getLogger("nlp_search_api")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)

DEFAULT_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000"
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv("ALLOWED_ORIGINS", DEFAULT_ORIGINS).split(",")
    if origin.strip()
]

engine: DocumentIntelligenceEngine | None = None


def _sanitize_for_json(value: Any) -> Any:
    """Recursively replace non-finite floats and exceptions for safe JSON output."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, BaseException):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(item) for item in value]
    return value


def _reject_bool(value: Any) -> Any:
    """Prevent Python booleans (subclass of int) from passing numeric validation."""
    if isinstance(value, bool):
        raise ValueError("Boolean values are not allowed for numeric fields.")
    return value


def _validate_non_empty_text(value: Any, min_len: int, max_len: int) -> str:
    """Ensure text is a non-blank string with alphabetic content within length bounds."""
    if not isinstance(value, str):
        raise ValueError("Expected a text string.")
    cleaned = value.strip()
    if len(cleaned) < min_len:
        raise ValueError(f"Text must contain at least {min_len} non-whitespace characters.")
    if len(cleaned) > max_len:
        raise ValueError(f"Text must be at most {max_len} characters long.")
    if not re.search(r"[A-Za-z]", cleaned):
        raise ValueError("Text must contain alphabetic words.")
    return cleaned


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Load the trained classifier and semantic search index once at startup."""
    global engine
    try:
        engine = DocumentIntelligenceEngine()
    except FileNotFoundError:
        engine = None
    yield
    engine = None


app = FastAPI(
    title="Business Document Classifier & Semantic Search API",
    description=(
        "Automatically route unstructured customer support tickets to the right "
        "department, explain the key phrases driving each decision, and search "
        "historical cases with hybrid TF-IDF + TruncatedSVD semantic retrieval."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.middleware("http")
async def request_telemetry_middleware(request: Request, call_next):
    """Attach X-Request-ID and X-Process-Time-Ms headers and emit structured JSON logs."""
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{latency_ms:.2f}"
    logger.info(
        json.dumps(
            {
                "event": "http_request",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "latency_ms": latency_ms,
            }
        )
    )
    return response


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Any, exc: RequestValidationError) -> JSONResponse:
    """Return safe HTTP 422 JSON even when the raw request contains NaN/Infinity."""
    return JSONResponse(
        status_code=422,
        content={"detail": _sanitize_for_json(exc.errors())},
    )


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    top_k_similar: int = Field(default=3, ge=0, le=10)
    top_k_terms: int = Field(default=5, ge=0, le=10)

    @field_validator("text", mode="before")
    @classmethod
    def check_text(cls, value: Any) -> str:
        return _validate_non_empty_text(value, min_len=3, max_len=5000)

    @field_validator("top_k_similar", "top_k_terms", mode="before")
    @classmethod
    def check_int_no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)


class BatchClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    texts: list[str] = Field(..., min_length=1, max_length=50)
    top_k_similar: int = Field(default=0, ge=0, le=5)

    @field_validator("texts", mode="before")
    @classmethod
    def check_texts(cls, value: Any) -> list[str]:
        if not isinstance(value, list):
            raise ValueError("Expected a list of ticket strings.")
        return [_validate_non_empty_text(item, min_len=3, max_len=5000) for item in value]

    @field_validator("top_k_similar", mode="before")
    @classmethod
    def check_top_k_no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    top_k: int = Field(default=5, ge=1, le=25)
    department: str | None = Field(default=None, max_length=100)
    semantic_weight: float = Field(default=0.45, ge=0.0, le=1.0)

    @field_validator("query", mode="before")
    @classmethod
    def check_query(cls, value: Any) -> str:
        return _validate_non_empty_text(value, min_len=2, max_len=500)

    @field_validator("department", mode="before")
    @classmethod
    def check_department(cls, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Department filter must be a text string or null.")
        stripped = value.strip()
        return stripped if stripped else None

    @field_validator("top_k", mode="before")
    @classmethod
    def check_top_k_no_bool(cls, value: Any) -> Any:
        return _reject_bool(value)

    @field_validator("semantic_weight", mode="before")
    @classmethod
    def check_weight(cls, value: Any) -> Any:
        value = _reject_bool(value)
        if isinstance(value, (int, float)) and not math.isfinite(float(value)):
            raise ValueError("semantic_weight must be a finite number between 0 and 1.")
        return value


def _require_engine() -> DocumentIntelligenceEngine:
    """Return the loaded NLP engine or raise HTTP 503 if unavailable."""
    if engine is None:
        raise HTTPException(
            status_code=503,
            detail="NLP engine is not loaded. Run training and index scripts first.",
        )
    return engine


@app.get("/", include_in_schema=False)
def serve_frontend() -> Any:
    if STATIC_INDEX.exists():
        return FileResponse(STATIC_INDEX)
    return JSONResponse(
        content={"service": "Business Document NLP Search", "ui": "not_built_yet"}
    )


@app.get("/health")
def health_check() -> JSONResponse:
    if engine is None:
        return JSONResponse(
            status_code=503,
            content={
                "status": "engine_not_loaded",
                "engine_loaded": False,
                "model_name": None,
                "num_documents": 0,
                "num_departments": 0,
            },
        )
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "engine_loaded": True,
            "model_name": engine.model_name,
            "num_documents": int(engine.index_metadata["num_documents"]),
            "num_departments": len(engine.classes),
        },
    )


@app.get("/categories")
def list_categories() -> dict[str, Any]:
    active = _require_engine()
    cats = active.list_categories()
    return {"count": len(cats), "categories": cats}


@app.post("/classify")
def classify_ticket(request: ClassifyRequest) -> dict[str, Any]:
    active = _require_engine()
    try:
        return active.classify(
            text=request.text,
            top_k_similar=request.top_k_similar,
            top_k_terms=request.top_k_terms,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/classify/batch")
def classify_tickets_batch(request: BatchClassifyRequest) -> dict[str, Any]:
    active = _require_engine()
    try:
        results = active.classify_batch(
            texts=request.texts,
            top_k_similar=request.top_k_similar,
        )
        return {"count": len(results), "results": results}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/search")
def search_tickets(request: SearchRequest) -> dict[str, Any]:
    active = _require_engine()
    try:
        return active.search(
            query=request.query,
            top_k=request.top_k,
            department=request.department,
            semantic_weight=request.semantic_weight,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
