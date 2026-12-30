"""Automated FastAPI endpoint, validation, security, and UI tests for Project 3."""

from __future__ import annotations

import re

import pytest
from fastapi.testclient import TestClient

import src.api as api_module
from src.api import app
from src.data_loader import load_tickets

SAMPLE_TICKET = {
    "text": "I was charged twice on my card statement and want a refund.",
    "top_k_similar": 3,
    "top_k_terms": 5,
}

SAMPLE_SEARCH = {
    "query": "currency fee while traveling abroad",
    "top_k": 5,
}


@pytest.fixture(scope="module")
def client():
    """Load the NLP engine once for all API tests."""
    with TestClient(app) as test_client:
        yield test_client


def test_health_endpoint_ok(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["engine_loaded"] is True
    assert body["num_documents"] == len(load_tickets())
    assert body["num_documents"] >= 12900
    assert body["num_departments"] == 6


def test_health_returns_503_when_engine_missing(client: TestClient) -> None:
    saved = api_module.engine
    api_module.engine = None
    try:
        response = client.get("/health")
        assert response.status_code == 503
        body = response.json()
        assert body["status"] == "engine_not_loaded"
        assert body["engine_loaded"] is False
    finally:
        api_module.engine = saved


def test_frontend_ui_served_clean_and_jargon_free(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    html = response.text
    assert "Support Document Hub" in html
    assert "constellationBgCanvas" in html
    assert "<code>" not in html.lower()

    visible = re.sub(r"<script.*?</script>", "", html, flags=re.S | re.I)
    visible = re.sub(r"<style.*?</style>", "", visible, flags=re.S | re.I)
    visible = re.sub(r"<!--.*?-->", "", visible, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", visible)

    forbidden = (
        "RMSE",
        "Macro-F1",
        "TF-IDF",
        "TruncatedSVD",
        "LinearSVC",
        "cosine",
        "FastAPI",
        "Pydantic",
        "CORS",
        "Banking77",
        "TKT-",
        "/docs",
        "/health",
        "/categories",
    )
    for term in forbidden:
        if term.startswith("/"):
            assert term not in text, f"Found technical path in UI: {term}"
        else:
            assert not re.search(r"\b" + re.escape(term) + r"\b", text, flags=re.I), (
                f"Found jargon term in UI: {term}"
            )


def test_categories_endpoint(client: TestClient) -> None:
    response = client.get("/categories")
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 6
    counts = [item["ticket_count"] for item in body["categories"]]
    assert counts == sorted(counts, reverse=True)


def test_classify_single_endpoint(client: TestClient) -> None:
    response = client.post("/classify", json=SAMPLE_TICKET)
    assert response.status_code == 200
    body = response.json()
    assert body["department"] == "Disputes, Fees & Refunds"
    assert body["confidence"] > 0.80
    assert body["confidence_level"] == "High"
    assert len(body["key_terms"]) > 0
    assert len(body["similar_tickets"]) == 3
    assert len(body["all_probabilities"]) == 6


def test_classify_batch_endpoint(client: TestClient) -> None:
    response = client.post(
        "/classify/batch",
        json={
            "texts": [
                "My physical debit card has not arrived yet.",
                "What exchange rate do you offer for EUR?",
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["results"][0]["department"] == "Card Services"
    assert body["results"][1]["department"] == "Foreign Exchange"


def test_classify_empty_batch_returns_422(client: TestClient) -> None:
    response = client.post("/classify/batch", json={"texts": []})
    assert response.status_code == 422


def test_classify_blank_text_returns_422(client: TestClient) -> None:
    response = client.post("/classify", json={"text": "     "})
    assert response.status_code == 422


def test_classify_short_text_returns_422(client: TestClient) -> None:
    response = client.post("/classify", json={"text": "hi"})
    assert response.status_code == 422


def test_classify_extra_typo_field_returns_422(client: TestClient) -> None:
    payload = dict(SAMPLE_TICKET, message="extra field")
    response = client.post("/classify", json=payload)
    assert response.status_code == 422


def test_classify_boolean_numeric_returns_422(client: TestClient) -> None:
    payload = dict(SAMPLE_TICKET, top_k_similar=True)
    response = client.post("/classify", json=payload)
    assert response.status_code == 422


def test_search_unfiltered_endpoint(client: TestClient) -> None:
    response = client.post("/search", json=SAMPLE_SEARCH)
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 5
    scores = [item["similarity_score"] for item in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_search_with_department_filter(client: TestClient) -> None:
    response = client.post(
        "/search",
        json={
            "query": "deposit paycheck into balance",
            "top_k": 4,
            "department": "Transfers & Deposits",
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] > 0
    assert all(item["department"] == "Transfers & Deposits" for item in body["results"])


def test_search_unknown_department_returns_422(client: TestClient) -> None:
    response = client.post(
        "/search",
        json={"query": "refund fee", "department": "Unknown Team"},
    )
    assert response.status_code == 422


def test_search_oov_query_returns_empty_200(client: TestClient) -> None:
    response = client.post("/search", json={"query": "zxqjvplm", "top_k": 5})
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 0
    assert body["results"] == []


def test_search_nan_json_returns_422_not_500(client: TestClient) -> None:
    response = client.post(
        "/search",
        content='{"query": "card fee", "semantic_weight": NaN}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_search_infinity_json_returns_422_not_500(client: TestClient) -> None:
    response = client.post(
        "/search",
        content='{"query": "card fee", "semantic_weight": Infinity}',
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 422


def test_cors_blocks_unlisted_origin(client: TestClient) -> None:
    response = client.options(
        "/classify",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    allow_origin = response.headers.get("access-control-allow-origin")
    assert allow_origin not in {"*", "https://evil.example.com"}


def test_classify_punctuation_and_digits_only_return_422(client: TestClient) -> None:
    for bad_text in ("!!!!!!", "1234567890"):
        response = client.post("/classify", json={"text": bad_text})
        assert response.status_code == 422


def test_search_punctuation_only_returns_422(client: TestClient) -> None:
    response = client.post("/search", json={"query": "!!!"})
    assert response.status_code == 422


def test_classify_batch_rejects_single_blank_or_oversized(client: TestClient) -> None:
    mixed = client.post("/classify/batch", json={"texts": ["Valid card issue", "   "]})
    assert mixed.status_code == 422

    oversized = client.post("/classify/batch", json={"texts": ["Valid card issue"] * 51})
    assert oversized.status_code == 422


def test_telemetry_headers_attached_and_propagated(client: TestClient) -> None:
    r1 = client.get("/health")
    assert r1.status_code == 200
    assert "x-request-id" in r1.headers and len(r1.headers["x-request-id"]) > 0
    assert float(r1.headers["x-process-time-ms"]) >= 0.0

    r2 = client.get("/health", headers={"X-Request-ID": "nlp-trace-42"})
    assert r2.status_code == 200
    assert r2.headers["x-request-id"] == "nlp-trace-42"


def test_static_modular_assets_served(client: TestClient) -> None:
    for path in ("/static/styles.css", "/static/app.js", "/static/scene.js"):
        res = client.get(path)
        assert res.status_code == 200
        assert len(res.text) > 100


def test_cors_preflight_restricts_headers_to_content_type(client: TestClient) -> None:
    res = client.options(
        "/classify",
        headers={
            "Origin": "http://127.0.0.1:8000",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )
    assert res.status_code == 200
    allowed = res.headers.get("access-control-allow-headers", "").lower()
    assert "content-type" in allowed
    assert "*" not in allowed


