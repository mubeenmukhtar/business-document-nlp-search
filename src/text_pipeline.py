"""Reusable, leak-free text preprocessing and TF-IDF pipeline components.

Shared identically by model training (src/train.py), semantic search
(src/search.py), and live FastAPI inference (src/api.py) to eliminate
train/serve skew and prevent cross-validation leakage.
"""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.pipeline import Pipeline

# Preserve negations, directional particles, and domain-meaningful terms that
# scikit-learn's default English stop-word list would otherwise discard.
PRESERVED_STOP_WORDS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "nor",
        "never",
        "cannot",
        "nothing",
        "neither",
        "without",
        "top",
        "up",
        "out",
        "off",
        "back",
        "into",
        "over",
        "down",
        "still",
        "yet",
        "again",
        "bill",
        "amount",
        "detail",
        "interest",
        "name",
        "system",
    }
)

CUSTOM_STOP_WORDS: frozenset[str] = ENGLISH_STOP_WORDS - PRESERVED_STOP_WORDS
STOP_WORDS_LIST: list[str] = sorted(CUSTOM_STOP_WORDS)

# Compiled regex patterns for fast, deterministic normalization
_URL_RE = re.compile(r"(?:https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_LONG_DIGITS_RE = re.compile(r"\b\d{4,}\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE = re.compile(r"\s+")

_CONTRACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan't\b"), "cannot"),
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bdidn't\b"), "did not"),
    (re.compile(r"\bdoesn't\b"), "does not"),
    (re.compile(r"\bdon't\b"), "do not"),
    (re.compile(r"\bhaven't\b"), "have not"),
    (re.compile(r"\bhasn't\b"), "has not"),
    (re.compile(r"\bisn't\b"), "is not"),
    (re.compile(r"\baren't\b"), "are not"),
    (re.compile(r"\bwasn't\b"), "was not"),
    (re.compile(r"\bweren't\b"), "were not"),
    (re.compile(r"\bcouldn't\b"), "could not"),
    (re.compile(r"\bwouldn't\b"), "would not"),
    (re.compile(r"\bshouldn't\b"), "should not"),
    (re.compile(r"\bi'm\b"), "i am"),
    (re.compile(r"\bi've\b"), "i have"),
    (re.compile(r"\bit's\b"), "it is"),
)

_VARIANT_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\btop[\s-]?ups?\b"), "top up"),
    (re.compile(r"\be-mail\b"), "email"),
    (re.compile(r"\brecognised\b"), "recognized"),
    (re.compile(r"\bauthorised\b"), "authorized"),
    (re.compile(r"\bcancelled\b"), "canceled"),
)


def clean_text(text: object) -> str:
    """Deterministically normalize a single support ticket or search query."""
    if text is None:
        return ""
    if isinstance(text, (float, np.floating)) and np.isnan(text):
        return ""
    if not isinstance(text, str):
        if pd.isna(text):
            return ""
        text = str(text)

    normalized = text.lower()
    normalized = (
        normalized.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
    )

    normalized = _URL_RE.sub(" ", normalized)
    normalized = _EMAIL_RE.sub(" ", normalized)

    for pattern, replacement in _CONTRACTION_PATTERNS:
        normalized = pattern.sub(replacement, normalized)

    for pattern, replacement in _VARIANT_PATTERNS:
        normalized = pattern.sub(replacement, normalized)

    normalized = _LONG_DIGITS_RE.sub(" ", normalized)
    normalized = _NON_ALNUM_RE.sub(" ", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized


class TextCleaner(BaseEstimator, TransformerMixin):
    """Stateless, joblib-serializable scikit-learn text cleaning transformer."""

    def fit(self, X: Any, y: Any = None) -> "TextCleaner":
        return self

    def transform(self, X: Any) -> list[str]:
        if isinstance(X, pd.DataFrame):
            if X.shape[1] != 1:
                raise ValueError(f"TextCleaner expects a single text column, got {X.shape[1]}")
            values = X.iloc[:, 0].tolist()
        elif isinstance(X, np.ndarray) and X.ndim == 2:
            if X.shape[1] != 1:
                raise ValueError(f"TextCleaner expects a single text column, got {X.shape[1]}")
            values = X[:, 0].tolist()
        else:
            values = list(X)
        return [clean_text(item) for item in values]


def build_tfidf_vectorizer(
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2,
    max_df: float = 0.95,
    max_features: int = 20000,
) -> TfidfVectorizer:
    """Create the shared sublinear TF-IDF vectorizer with domain stop words."""
    return TfidfVectorizer(
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
        stop_words=STOP_WORDS_LIST,
        token_pattern=r"(?u)\b[a-z][a-z0-9]+\b",
        dtype=np.float32,
    )


def build_text_pipeline(estimator: BaseEstimator) -> Pipeline:
    """Wrap text cleaning, TF-IDF vectorization, and a classifier into one Pipeline."""
    return Pipeline(
        [
            ("cleaner", TextCleaner()),
            ("tfidf", build_tfidf_vectorizer()),
            ("clf", estimator),
        ]
    )


if __name__ == "__main__":
    from src.data_loader import load_tickets

    print("=" * 64)
    print("TEXT PREPROCESSING & TF-IDF PIPELINE VERIFICATION")
    print("=" * 64)

    samples = [
        "I didn't receive my replacement card — can't activate it!",
        "There's an un-authorised charge I haven't recognised on top-up #123456.",
        "Please check https://example.com/help or e-mail support@bank.org ASAP.",
        "My topup was cancelled twice and it’s still pending!",
        None,
    ]
    print("Edge-Case Normalization Examples:")
    for raw in samples:
        cleaned = clean_text(raw)
        assert cleaned == clean_text(cleaned), f"Non-idempotent clean_text on {raw!r}"
        print(f"  RAW:   {raw!r}")
        print(f"  CLEAN: {cleaned!r}")

    df = load_tickets()
    feat_pipe = Pipeline(
        [
            ("cleaner", TextCleaner()),
            ("tfidf", build_tfidf_vectorizer()),
        ]
    )
    cleaned_texts = feat_pipe.named_steps["cleaner"].transform(df["text"])
    empty_count = sum(1 for t in cleaned_texts if not t)
    non_idempotent = sum(1 for t in df["text"] if clean_text(t) != clean_text(clean_text(t)))

    matrix = feat_pipe.fit_transform(df["text"])
    vocab = feat_pipe.named_steps["tfidf"].vocabulary_
    total_cells = matrix.shape[0] * matrix.shape[1]
    sparsity = 100.0 * (1.0 - matrix.nnz / max(total_cells, 1))
    avg_terms = matrix.nnz / max(matrix.shape[0], 1)

    print("-" * 64)
    print(f"Documents processed:        {len(df):,}")
    print(f"Empty cleaned rows:         {empty_count}")
    print(f"Non-idempotent rows:        {non_idempotent}")
    print(f"TF-IDF matrix shape:        {matrix.shape[0]:,} x {matrix.shape[1]:,}")
    print(f"Vocabulary size:            {len(vocab):,}")
    print(f"Stop words removed count:   {len(STOP_WORDS_LIST)} (preserved {len(PRESERVED_STOP_WORDS)} domain/negation words)")
    print(f"Matrix sparsity:            {sparsity:.2f}%")
    print(f"Avg non-zero terms/ticket:  {avg_terms:.2f}")

    print("-" * 64)
    print("Key Support Bigram Check:")
    key_bigrams = [
        "not recognized",
        "exchange rate",
        "top up",
        "charged twice",
        "pin blocked",
        "cash withdrawal",
    ]
    for phrase in key_bigrams:
        status = "PRESENT" if phrase in vocab else "MISSING"
        print(f"  {phrase:<20} {status}")
    print("=" * 64)
