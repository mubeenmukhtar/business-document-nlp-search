"""Hybrid semantic document search engine and unified ticket inference service.

Combines sparse TF-IDF lexical matching with 128-dimensional L2-normalized
TruncatedSVD latent semantic embeddings (cosine similarity) for fast
plain-English retrieval across all 13,014 historical support tickets.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import Normalizer

from src.data_loader import load_tickets
from src.text_pipeline import TextCleaner, build_tfidf_vectorizer, clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
INDEX_PATH = PROJECT_ROOT / "models" / "semantic_index.joblib"
MODEL_PATH = PROJECT_ROOT / "models" / "document_classifier.joblib"

SVD_COMPONENTS = 128
RANDOM_STATE = 42
DEFAULT_SEMANTIC_WEIGHT = 0.45
MIN_SIMILARITY_THRESHOLD = 0.02


def build_semantic_index(force: bool = False) -> dict[str, Any]:
    """Build and persist the hybrid TF-IDF + TruncatedSVD semantic search index."""
    if INDEX_PATH.exists() and not force:
        return joblib.load(INDEX_PATH)

    df = load_tickets()
    cleaner = TextCleaner()
    cleaned_texts = cleaner.transform(df["text"])

    vectorizer = build_tfidf_vectorizer()
    tfidf_matrix = vectorizer.fit_transform(cleaned_texts).astype(np.float32)

    n_components = min(SVD_COMPONENTS, max(2, tfidf_matrix.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=RANDOM_STATE)
    raw_dense = svd.fit_transform(tfidf_matrix).astype(np.float32)

    normalizer = Normalizer(copy=False)
    dense_embeddings = normalizer.fit_transform(raw_dense).astype(np.float32)
    explained_variance = float(svd.explained_variance_ratio_.sum())

    total = len(df)
    dept_counts = [
        {
            "department": str(dept),
            "ticket_count": int(cnt),
            "share_pct": round(100.0 * int(cnt) / max(total, 1), 1),
        }
        for dept, cnt in df["department"].value_counts().items()
    ]

    bundle: dict[str, Any] = {
        "cleaner": cleaner,
        "vectorizer": vectorizer,
        "svd": svd,
        "tfidf_matrix": tfidf_matrix,
        "dense_embeddings": dense_embeddings,
        "doc_ids": df["doc_id"].astype(str).to_numpy(),
        "texts": df["text"].astype(str).to_numpy(),
        "departments": df["department"].astype(str).to_numpy(),
        "topics": df["topic"].astype(str).to_numpy(),
        "department_counts": dept_counts,
        "metadata": {
            "num_documents": int(total),
            "vocab_size": int(tfidf_matrix.shape[1]),
            "embedding_dim": int(n_components),
            "svd_explained_variance": round(explained_variance, 4),
        },
    }

    INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, INDEX_PATH, compress=3)
    return bundle


def _confidence_tier(score: float) -> str:
    """Convert calibrated top probability into an intuitive confidence label."""
    if score >= 0.80:
        return "High"
    if score >= 0.55:
        return "Medium"
    return "Low"


class DocumentIntelligenceEngine:
    """Unified runtime engine for ticket classification, explanations, and search."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        index_path: Path = INDEX_PATH,
    ) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Classifier bundle not found at {model_path}. Run `python -m src.train` first."
            )
        if not index_path.exists():
            raise FileNotFoundError(
                f"Semantic index not found at {index_path}. Run `python -m src.search` first."
            )

        model_bundle = joblib.load(model_path)
        index_bundle = joblib.load(index_path)

        # Classifier components (fit strictly on 80% training split)
        self.pipeline = model_bundle["pipeline"]
        self.cleaner = self.pipeline.named_steps["cleaner"]
        self.clf_tfidf = self.pipeline.named_steps["tfidf"]
        self.clf = self.pipeline.named_steps["clf"]
        self.model_name: str = str(model_bundle["model_name"])
        self.classes: list[str] = [str(c) for c in model_bundle["classes"]]
        self.feature_names: np.ndarray = np.asarray(model_bundle["feature_names"])
        self.class_weights: np.ndarray = np.asarray(
            model_bundle["class_weights"], dtype=np.float32
        )

        # Semantic search index components (full ticket history)
        self.search_vectorizer = index_bundle["vectorizer"]
        self.svd = index_bundle["svd"]
        self.tfidf_matrix = index_bundle["tfidf_matrix"]
        self.dense_embeddings: np.ndarray = np.asarray(
            index_bundle["dense_embeddings"], dtype=np.float32
        )
        self.doc_ids: np.ndarray = index_bundle["doc_ids"]
        self.texts: np.ndarray = index_bundle["texts"]
        self.departments: np.ndarray = index_bundle["departments"]
        self.topics: np.ndarray = index_bundle["topics"]
        self.department_counts: list[dict[str, Any]] = index_bundle["department_counts"]
        self.index_metadata: dict[str, Any] = index_bundle["metadata"]

        # Precompute O(1) case-insensitive department lookup and boolean masks
        self._canonical_depts: dict[str, str] = {
            item["department"].lower(): item["department"]
            for item in self.department_counts
        }
        self._dept_indices: dict[str, np.ndarray] = {
            item["department"]: np.flatnonzero(self.departments == item["department"])
            for item in self.department_counts
        }

    def list_categories(self) -> list[dict[str, Any]]:
        """Return all departments sorted descending by historical ticket count."""
        return [dict(item) for item in self.department_counts]

    def search(
        self,
        query: str,
        top_k: int = 5,
        department: str | None = None,
        semantic_weight: float = DEFAULT_SEMANTIC_WEIGHT,
        exclude_exact_match: bool = False,
    ) -> dict[str, Any]:
        """Run hybrid TF-IDF + TruncatedSVD cosine similarity search."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query must be a non-empty string.")
        if not (1 <= top_k <= 50):
            raise ValueError("top_k must be between 1 and 50.")
        if not (0.0 <= semantic_weight <= 1.0):
            raise ValueError("semantic_weight must be between 0.0 and 1.0.")

        canonical_dept: str | None = None
        if department is not None and department.strip():
            key = department.strip().lower()
            if key not in self._canonical_depts:
                valid = ", ".join(self._canonical_depts.values())
                raise ValueError(f"Unknown department '{department}'. Valid options: {valid}")
            canonical_dept = self._canonical_depts[key]

        cleaned_query = clean_text(query)
        if not cleaned_query:
            return {
                "query": query.strip(),
                "department_filter": canonical_dept,
                "count": 0,
                "results": [],
            }

        q_sparse = self.search_vectorizer.transform([cleaned_query]).astype(np.float32)
        if q_sparse.nnz == 0:
            return {
                "query": query.strip(),
                "department_filter": canonical_dept,
                "count": 0,
                "results": [],
            }

        # Sparse lexical cosine similarity (rows are already L2-normalized)
        lexical_all = (self.tfidf_matrix @ q_sparse.T).toarray().ravel()
        lexical_all = np.clip(lexical_all, 0.0, 1.0)

        # Dense latent semantic cosine similarity via L2-normalized SVD vector
        q_dense = self.svd.transform(q_sparse).astype(np.float32).ravel()
        q_norm = float(np.linalg.norm(q_dense))
        if q_norm > 1e-12:
            q_dense = q_dense / q_norm
            semantic_all = np.clip(self.dense_embeddings @ q_dense, 0.0, 1.0)
        else:
            semantic_all = np.zeros(len(self.doc_ids), dtype=np.float32)

        w = float(semantic_weight)
        hybrid_all = (1.0 - w) * lexical_all + w * semantic_all

        if canonical_dept is not None:
            candidate_idx = self._dept_indices[canonical_dept]
            candidate_scores = hybrid_all[candidate_idx]
        else:
            candidate_idx = None
            candidate_scores = hybrid_all

        n_candidates = len(candidate_scores)
        if n_candidates == 0:
            return {
                "query": query.strip(),
                "department_filter": canonical_dept,
                "count": 0,
                "results": [],
            }

        fetch_k = min(top_k + 5, n_candidates) if exclude_exact_match else min(top_k, n_candidates)
        if fetch_k < n_candidates:
            top_local = np.argpartition(candidate_scores, -fetch_k)[-fetch_k:]
            top_local = top_local[np.argsort(candidate_scores[top_local])[::-1]]
        else:
            top_local = np.argsort(candidate_scores)[::-1]

        results: list[dict[str, Any]] = []
        for loc in top_local:
            score = float(candidate_scores[loc])
            if score <= MIN_SIMILARITY_THRESHOLD:
                continue
            row_idx = int(candidate_idx[loc]) if candidate_idx is not None else int(loc)
            doc_text = str(self.texts[row_idx])
            if exclude_exact_match and clean_text(doc_text) == cleaned_query:
                continue
            results.append(
                {
                    "doc_id": str(self.doc_ids[row_idx]),
                    "text": doc_text,
                    "department": str(self.departments[row_idx]),
                    "topic": str(self.topics[row_idx]),
                    "similarity_score": round(score, 4),
                    "lexical_score": round(float(lexical_all[row_idx]), 4),
                    "semantic_score": round(float(semantic_all[row_idx]), 4),
                }
            )
            if len(results) >= top_k:
                break

        return {
            "query": query.strip(),
            "department_filter": canonical_dept,
            "count": len(results),
            "results": results,
        }

    def classify(
        self,
        text: str,
        top_k_similar: int = 3,
        top_k_terms: int = 5,
    ) -> dict[str, Any]:
        """Classify a single ticket, explain top phrases, and fetch similar cases."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Ticket text must be a non-empty string.")
        if not (0 <= top_k_similar <= 20):
            raise ValueError("top_k_similar must be between 0 and 20.")
        if not (0 <= top_k_terms <= 15):
            raise ValueError("top_k_terms must be between 0 and 15.")

        cleaned = clean_text(text)
        x_tfidf = self.clf_tfidf.transform([cleaned])

        # Honest maximum-entropy fallback when zero tokens exist in vocabulary
        if x_tfidf.nnz == 0:
            uniform_p = 1.0 / max(len(self.classes), 1)
            return {
                "department": self.classes[0],
                "confidence": round(uniform_p, 4),
                "confidence_level": "Low",
                "model_name": self.model_name,
                "key_terms": [],
                "all_probabilities": [
                    {"department": dept, "probability": round(uniform_p, 4)}
                    for dept in self.classes
                ],
                "similar_tickets": [],
            }

        probs = np.asarray(self.clf.predict_proba(x_tfidf)[0], dtype=np.float64)

        pred_idx = int(np.argmax(probs))
        pred_dept = self.classes[pred_idx]
        confidence = float(probs[pred_idx])

        prob_rows = sorted(
            [
                {
                    "department": self.classes[i],
                    "probability": round(float(probs[i]), 4),
                }
                for i in range(len(self.classes))
            ],
            key=lambda item: item["probability"],
            reverse=True,
        )

        # Exact linear feature contribution: tf-idf weight * learned class weight
        key_terms: list[dict[str, Any]] = []
        if top_k_terms > 0 and x_tfidf.nnz > 0:
            row = x_tfidf.getrow(0)
            col_indices = row.indices
            values = row.data
            contribs = values * self.class_weights[pred_idx, col_indices]
            pos_mask = contribs > 0.0
            if np.any(pos_mask):
                pos_cols = col_indices[pos_mask]
                pos_vals = contribs[pos_mask]
                order = np.argsort(pos_vals)[::-1][:top_k_terms]
                key_terms = [
                    {
                        "term": str(self.feature_names[pos_cols[o]]),
                        "weight": round(float(pos_vals[o]), 4),
                    }
                    for o in order
                ]

        similar_tickets: list[dict[str, Any]] = []
        if top_k_similar > 0:
            similar_tickets = self.search(
                text, top_k=top_k_similar, exclude_exact_match=True
            )["results"]

        return {
            "department": pred_dept,
            "confidence": round(confidence, 4),
            "confidence_level": _confidence_tier(confidence),
            "model_name": self.model_name,
            "key_terms": key_terms,
            "all_probabilities": prob_rows,
            "similar_tickets": similar_tickets,
        }

    def classify_batch(
        self,
        texts: list[str],
        top_k_similar: int = 0,
    ) -> list[dict[str, Any]]:
        """Classify multiple support tickets in one request."""
        if not texts:
            raise ValueError("Batch texts list cannot be empty.")
        return [self.classify(t, top_k_similar=top_k_similar) for t in texts]


if __name__ == "__main__":
    print("=" * 72)
    print("HYBRID SEMANTIC SEARCH INDEX BUILD & ENGINE VERIFICATION")
    print("=" * 72)

    bundle = build_semantic_index(force=True)
    size_mb = INDEX_PATH.stat().st_size / (1024 * 1024)
    meta = bundle["metadata"]
    print(f"Documents indexed:      {meta['num_documents']:,}")
    print(f"TF-IDF vocabulary size: {meta['vocab_size']:,}")
    print(f"Dense SVD dimension:    {meta['embedding_dim']}")
    print(f"SVD explained variance: {meta['svd_explained_variance'] * 100:.2f}%")
    print(f"Compressed index size:  {size_mb:.2f} MB ({INDEX_PATH})")

    engine = DocumentIntelligenceEngine()
    print("-" * 72)
    print("Classification + Keyword Explanation Verification (5 Tickets):")
    test_tickets = [
        ("Card Services", "My new debit card has not arrived yet and I cannot activate it."),
        ("Disputes, Fees & Refunds", "I was charged twice on my statement for the same purchase."),
        ("Cash & ATM", "The ATM swallowed my card and gave me the wrong amount of cash."),
        ("Foreign Exchange", "What exchange rate do you use when converting GBP to EUR?"),
        ("Account & Security", "I forgot my app passcode and need to verify my identity."),
    ]
    for expected, text in test_tickets:
        res = engine.classify(text, top_k_similar=2, top_k_terms=4)
        terms = ", ".join(t["term"] for t in res["key_terms"])
        ok = "OK" if res["department"] == expected else "MISMATCH"
        print(
            f"  [{ok}] Expected={expected:<24} Pred={res['department']:<24} "
            f"Conf={res['confidence']:.3f} ({res['confidence_level']}) | Terms: {terms}"
        )

    print("-" * 72)
    print("Semantic Search Verification:")
    search_tests = [
        ("money stolen from my account", None),
        ("unable to deposit paycheck into balance", "Transfers & Deposits"),
        ("currency fee while traveling abroad", None),
        ("zxqjvplm", None),
    ]
    for query, dept in search_tests:
        res = engine.search(query, top_k=3, department=dept)
        label = f"'{query}'" + (f" [filter={dept}]" if dept else "")
        print(f"  Query: {label} -> {res['count']} hits")
        for hit in res["results"][:2]:
            print(
                f"    - {hit['doc_id']} | {hit['department']:<24} "
                f"score={hit['similarity_score']:.3f} (lex={hit['lexical_score']:.3f}, sem={hit['semantic_score']:.3f}) "
                f"| {hit['text'][:68]}"
            )

    print("-" * 72)
    # Latency benchmark (50 iterations)
    sample_q = "I got charged an unexpected fee on an international card payment"
    t0 = time.perf_counter()
    for _ in range(50):
        engine.classify(sample_q, top_k_similar=3)
    cls_ms = (time.perf_counter() - t0) * 1000.0 / 50.0

    t1 = time.perf_counter()
    for _ in range(50):
        engine.search(sample_q, top_k=5)
    srch_ms = (time.perf_counter() - t1) * 1000.0 / 50.0

    print(f"Avg classify() + top-3 similar latency: {cls_ms:.2f} ms")
    print(f"Avg search() top-5 latency:             {srch_ms:.2f} ms")
    print("=" * 72)
