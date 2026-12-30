"""Automated data, NLP pipeline, model evaluation, and semantic search tests."""

from __future__ import annotations

import json
import time

import joblib
import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import load_tickets
from src.search import DocumentIntelligenceEngine
from src.text_pipeline import STOP_WORDS_LIST, clean_text
from src.train import METRICS_PATH, MODEL_PATH


@pytest.fixture(scope="module")
def engine() -> DocumentIntelligenceEngine:
    """Load the trained classifier and semantic search index once per module."""
    return DocumentIntelligenceEngine()


def test_dataset_integrity_and_deduplication() -> None:
    df = load_tickets()
    assert len(df) >= 12900
    assert df["department"].nunique() == 6
    assert df["intent"].nunique() == 77
    assert int(df.isna().sum().sum()) == 0
    assert int(df["word_count"].min()) >= 3

    keys = df["text"].astype(str).map(clean_text)
    assert keys.nunique() == len(df)
    assert (keys.str.len() > 0).all()


def test_text_cleaner_contractions_variants_and_idempotence() -> None:
    assert clean_text("I didn't get my card — can't activate it!") == (
        "i did not get my card cannot activate it"
    )
    assert clean_text("Un-authorised top-up charge I haven't recognised #123456.") == (
        "un authorized top up charge i have not recognized"
    )
    assert clean_text("Visit https://example.com or email help@bank.org") == (
        "visit or email"
    )
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""

    sample = "My topup was cancelled twice and it’s still pending!"
    once = clean_text(sample)
    assert once == clean_text(once)


def test_preserved_domain_stop_words_in_tfidf(engine: DocumentIntelligenceEngine) -> None:
    for term in ("not", "top", "up", "amount", "bill"):
        assert term not in STOP_WORDS_LIST

    vocab = engine.clf_tfidf.vocabulary_
    assert "top up" in vocab
    assert "not recognized" in vocab


def test_trained_model_beats_baseline_on_unseen_holdout() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    bundle = joblib.load(MODEL_PATH)
    df = load_tickets()

    test_ids = set(bundle["test_doc_ids"])
    test_df = df.loc[df["doc_id"].isin(test_ids)]
    assert len(test_df) == metrics["dataset"]["test_tickets"]

    preds = bundle["pipeline"].predict(test_df["text"])
    recomputed_f1 = float(f1_score(test_df["department"], preds, average="macro"))
    recomputed_acc = float(accuracy_score(test_df["department"], preds))

    selected = metrics["selected_model"]
    recorded = metrics["models"][selected]
    baseline_f1 = metrics["models"]["majority_baseline"]["test_macro_f1"]

    assert recomputed_f1 >= 0.94
    assert recomputed_acc >= 0.94
    assert abs(recomputed_f1 - recorded["test_macro_f1"]) < 1e-3
    assert abs(recomputed_acc - recorded["test_accuracy"]) < 1e-3
    assert recomputed_f1 - baseline_f1 > 0.80


def test_all_six_departments_high_f1() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    report = metrics["per_class_report"]
    assert len(report) == 6
    for dept, row in report.items():
        assert row["f1_score"] >= 0.90, f"Low F1 on {dept}: {row['f1_score']}"


def test_classifier_selected_strictly_by_cv_macro_f1() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    models = metrics["models"]
    best_by_cv = max(models.keys(), key=lambda name: models[name]["cv_macro_f1"])
    assert metrics["selected_model"] == best_by_cv


def test_engine_classify_routing_and_keyword_explanations(
    engine: DocumentIntelligenceEngine,
) -> None:
    samples = [
        ("Card Services", "My replacement debit card has not arrived and cannot be activated."),
        ("Transfers & Deposits", "My bank transfer deposit has not updated my balance yet."),
        ("Disputes, Fees & Refunds", "I was charged twice on my statement and need a refund."),
        ("Account & Security", "I forgot my app passcode and need to verify my identity."),
        ("Foreign Exchange", "What exchange rate applies when converting GBP to EUR?"),
        ("Cash & ATM", "The ATM swallowed my card and gave me the wrong cash amount."),
    ]
    for expected_dept, text in samples:
        res = engine.classify(text, top_k_similar=3, top_k_terms=5)
        assert res["department"] == expected_dept
        prob_sum = sum(item["probability"] for item in res["all_probabilities"])
        assert abs(prob_sum - 1.0) < 0.02
        assert len(res["key_terms"]) > 0
        assert all(item["weight"] > 0 for item in res["key_terms"])
        assert len(res["similar_tickets"]) == 3


def test_engine_semantic_search_synonym_and_typo_retrieval(
    engine: DocumentIntelligenceEngine,
) -> None:
    res = engine.search("currency fee while traveling abroad", top_k=5)
    assert res["count"] == 5
    scores = [item["similarity_score"] for item in res["results"]]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert res["results"][0]["department"] == "Foreign Exchange"


def test_engine_search_department_filter_strict(
    engine: DocumentIntelligenceEngine,
) -> None:
    res = engine.search(
        "machine gave wrong cash amount",
        top_k=5,
        department="cash & atm",
    )
    assert res["department_filter"] == "Cash & ATM"
    assert res["count"] > 0
    assert all(item["department"] == "Cash & ATM" for item in res["results"])


def test_engine_search_unknown_department_raises(
    engine: DocumentIntelligenceEngine,
) -> None:
    with pytest.raises(ValueError, match="Unknown department"):
        engine.search("card fee", department="Nonexistent Team")


def test_engine_search_oov_and_punctuation_returns_empty(
    engine: DocumentIntelligenceEngine,
) -> None:
    for query in ("zxqjvplm", "!!!???"):
        res = engine.search(query, top_k=5)
        assert res["count"] == 0
        assert res["results"] == []


def test_engine_inference_latency_under_budget(
    engine: DocumentIntelligenceEngine,
) -> None:
    query = "Unexpected fee on my international card payment"
    t0 = time.perf_counter()
    for _ in range(15):
        engine.search(query, top_k=5)
    avg_search_ms = (time.perf_counter() - t0) * 1000.0 / 15.0

    t1 = time.perf_counter()
    for _ in range(15):
        engine.classify(query, top_k_similar=3)
    avg_classify_ms = (time.perf_counter() - t1) * 1000.0 / 15.0

    assert avg_search_ms < 60.0, f"Search too slow: {avg_search_ms:.2f} ms"
    assert avg_classify_ms < 80.0, f"Classify too slow: {avg_classify_ms:.2f} ms"


def test_zero_cleaned_text_overlap_between_train_and_test() -> None:
    df = load_tickets()
    bundle = joblib.load(MODEL_PATH)
    test_ids = set(bundle["test_doc_ids"])

    train_keys = set(df.loc[~df["doc_id"].isin(test_ids), "text"].astype(str).map(clean_text))
    test_keys = set(df.loc[df["doc_id"].isin(test_ids), "text"].astype(str).map(clean_text))
    assert len(train_keys & test_keys) == 0


def test_probability_calibration_ece_low() -> None:
    df = load_tickets()
    bundle = joblib.load(MODEL_PATH)
    test_ids = set(bundle["test_doc_ids"])
    test_df = df.loc[df["doc_id"].isin(test_ids)]

    probs = bundle["pipeline"].predict_proba(test_df["text"])
    preds = bundle["pipeline"].classes_[np.argmax(probs, axis=1)]
    confs = np.max(probs, axis=1)
    correct = (preds == test_df["department"].to_numpy()).astype(float)

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (confs > lo) & (confs <= hi)
        if np.any(mask):
            ece += float((mask.sum() / len(confs)) * abs(correct[mask].mean() - confs[mask].mean()))
    assert ece < 0.05, f"ECE too high: {ece:.4f}"


def test_classify_oov_gibberish_returns_uniform_low_confidence(
    engine: DocumentIntelligenceEngine,
) -> None:
    res = engine.classify("zxqjvplm qwertyz", top_k_similar=3)
    assert res["confidence_level"] == "Low"
    assert res["confidence"] < 0.25
    assert res["key_terms"] == []
    assert res["similar_tickets"] == []


def test_retrieval_benchmark_hybrid_beats_single_modalities() -> None:
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    ret = metrics["retrieval_evaluation"]
    assert ret["query_count"] == 2596
    assert ret["top_k"] == 5
    by_w = {row["semantic_weight"]: row for row in ret["weight_sweep"]}
    assert 0.0 in by_w and 0.45 in by_w and 1.0 in by_w
    assert by_w[0.45]["topic_ndcg_at_5"] > by_w[0.0]["topic_ndcg_at_5"]
    assert by_w[0.45]["topic_ndcg_at_5"] > by_w[1.0]["topic_ndcg_at_5"]
    assert by_w[0.45]["dept_precision_at_5"] > by_w[0.0]["dept_precision_at_5"]


def test_classify_excludes_exact_self_match_in_similar_tickets(
    engine: DocumentIntelligenceEngine,
) -> None:
    exact_ticket = str(engine.texts[0])
    cleaned_target = clean_text(exact_ticket)
    res = engine.classify(exact_ticket, top_k_similar=3)
    assert len(res["similar_tickets"]) == 3
    for item in res["similar_tickets"]:
        assert clean_text(item["text"]) != cleaned_target


