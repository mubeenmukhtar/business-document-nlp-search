# Business Document Classifier & Semantic Search

End-to-end applied NLP application for automated customer support ticket routing, per-ticket keyword explanations, and hybrid semantic case retrieval across **12,976** real support inquiries, served through a hardened FastAPI REST API and a minimal **3D Vector Embedding Constellation** web interface.

## Overview

Operations teams lose hours manually reading incoming customer messages to route them to the right department and searching past records for similar issues. This project solves both problems in one reproducible pipeline:

- **Automatic Ticket Categorization:** Routes unstructured messages to one of **6 operational departments** with calibrated probabilities, confidence tiers (`High`, `Medium`, `Low`), and positive phrase-level explanations drawn from the winning model's linear weights.
- **Hybrid Semantic Case Search:** Blends sparse TF-IDF lexical matching (`55%`) with L2-normalized **128-dimensional `TruncatedSVD`** latent semantic embeddings (`45%`) so everyday questions surface relevant past tickets even when wording differs or contains typos.
- **Interactive 3D Web Workspace:** Clean studio-white interface with a 2-tab modal (**Categorize a Ticket** and **Search Past Cases**) backed by a live WebGL Three.js 3D embedding constellation (with automatic 2D Canvas fallback) that pulses the matched department cluster on every query.

## Dataset & Leakage Prevention

- **Source:** Public **PolyAI Banking77** human-authored customer support dataset (ACL 2020), `13,083` raw records (`10,003` train + `3,080` test) mapped cleanly across **77 / 77 intents** into **6 operational departments**.
- **Post-Cleaning Deduplication:** Deduplicating on the exact post-cleaning `clean_text()` key caught **42 cross-split duplicate keys** (`98` duplicate rows and `9` short `< 3`-word rows removed), yielding **12,976 strictly unique tickets** with **0 exact cleaned-text overlap** between the stratified 80% training set (`10,380`) and 20% unseen test set (`2,596`).
- **Domain-Aware Text Pipeline:** Shared `TextCleaner` transformer expands contractions (preserving negations such as `didn't -> did not`), normalizes UK/US and support spelling variants (`top-up -> top up`, `recognised -> recognized`), strips URLs/emails/4+ digit IDs, and rescues **25 critical domain stop words** (including `not`, `no`, `never`, `bill`, `amount`, and `top`) that scikit-learn's default English stop-word list would otherwise discard.
- **Zero Train/Serve Skew:** Training and inference execute the identical `TextCleaner -> TfidfVectorizer -> Calibrated LinearSVC` pipeline serialized in `models/document_classifier.joblib`. The semantic search index (`models/semantic_index.joblib`, `9.53 MB` compressed) is built separately over the full historical ticket corpus for retrieval.

| Department | Tickets | Share |
|---|---:|---:|
| Card Services | 3,479 | 26.8% |
| Transfers & Deposits | 3,309 | 25.5% |
| Disputes, Fees & Refunds | 2,400 | 18.5% |
| Account & Security | 1,518 | 11.7% |
| Foreign Exchange | 1,215 | 9.4% |
| Cash & ATM | 1,055 | 8.1% |

## Model Selection & Hold-Out Benchmarks

All 4 candidates were evaluated on the 80% training split using **5-fold Stratified CV Macro-F1** (to treat minority departments equally). The winner was selected **strictly by CV Macro-F1** with zero test-set peeking.

| Model | 5-Fold CV Macro-F1 | Hold-Out Test Macro-F1 | Test Accuracy | Test Log Loss |
|---|---:|---:|---:|---:|
| **Calibrated LinearSVC (Selected)** | **0.9518 (+/-0.0010)** | **0.9585** | **95.92%** | **0.1576** |
| Logistic Regression | 0.9480 (+/-0.0019) | 0.9546 | 95.57% | 0.1994 |
| Multinomial NB | 0.9290 (+/-0.0017) | 0.9370 | 94.07% | 0.2160 |
| Majority Baseline | 0.0705 (+/-0.0000) | 0.0705 | 26.81% | 26.3802 |

- **Probability Calibration:** Top-1 Expected Calibration Error (**ECE**) = **0.0262** on the unseen hold-out set.
- **Inference Latency:** Avg **`16.43 ms`** top-5 hybrid search and **`24.54 ms`** full classification + keyword explanation + top-3 similar cases.
- **OOV Safety:** Pure out-of-vocabulary alphabetic gibberish returns maximum-entropy uniform probabilities (**`16.7%` `Low` confidence**), empty `key_terms`, and empty `similar_tickets`.

### Per-Department Hold-Out Test Performance

| Department | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Foreign Exchange | 0.967 | 0.971 | 0.969 | 243 |
| Account & Security | 0.967 | 0.967 | 0.967 | 304 |
| Card Services | 0.964 | 0.966 | 0.965 | 696 |
| Transfers & Deposits | 0.960 | 0.967 | 0.963 | 662 |
| Cash & ATM | 0.952 | 0.938 | 0.945 | 211 |
| Disputes, Fees & Refunds | 0.945 | 0.938 | 0.941 | 480 |

## Evaluation Charts

![Model Comparison](reports/model_comparison.png)

![Confusion Matrix](reports/confusion_matrix.png)

![Top Predictive Terms](reports/top_keywords.png)

## API Endpoints

The FastAPI service enforces strict Pydantic v2 schemas (`extra="forbid"`), alphabetic content checks, boolean rejection on numeric fields, `NaN`/`Infinity`-safe HTTP `422` validation responses, configurable `ALLOWED_ORIGINS` CORS, and HTTP `503` degradation on `/health` when artifacts are missing.

| Method & Path | Description |
|---|---|
| `GET /` | Serves the interactive 3D Support Document Hub web UI |
| `GET /health` | Service health and loaded artifact metadata (`503` if unloaded) |
| `GET /categories` | Lists all 6 departments with historical ticket counts and shares |
| `POST /classify` | Routes one ticket with confidence, key terms, and similar past cases |
| `POST /classify/batch` | Classifies 1 to 50 tickets in a single request |
| `POST /search` | Hybrid TF-IDF + SVD semantic search with optional department filter |
| `GET /docs` | Interactive OpenAPI (Swagger) documentation |

### Example Requests

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"text": "I was charged twice on my card statement and want a refund.", "top_k_similar": 3, "top_k_terms": 5}'
```

```bash
curl -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "currency fee while traveling abroad", "top_k": 5}'
```

## Project Structure

```text
business-document-nlp-search/
├── data/
│   └── support_tickets.csv          # Cleaned, deduplicated Banking77 tickets (12,976 rows)
├── models/
│   ├── document_classifier.joblib   # Trained pipeline + weights for explanations
│   ├── semantic_index.joblib        # Compressed TF-IDF + 128-dim SVD index (9.53 MB)
│   └── metrics.json                 # Reproducible CV & hold-out test metrics
├── reports/
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── top_keywords.png
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Download, intent mapping, post-clean deduplication
│   ├── text_pipeline.py             # TextCleaner transformer & domain TF-IDF config
│   ├── train.py                     # Stratified 5-fold CV selection & chart generation
│   ├── search.py                    # Hybrid semantic index & DocumentIntelligenceEngine
│   └── api.py                       # Hardened FastAPI server
├── static/
│   └── index.html                   # Minimal 3D constellation UI & 2-tab modal workspace
├── tests/
│   ├── test_pipeline.py             # 15 data, leakage, calibration, and search tests
│   └── test_api.py                  # 21 API, validation, security, and UI tests
├── Dockerfile
├── .dockerignore
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Local Setup & Usage

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: rebuild dataset, models, and search index from scratch
python -m src.data_loader
python -m src.train
python -m src.search

# Run the live server
uvicorn src.api:app --reload
```

Open `http://127.0.0.1:8000` for the web interface (or `http://127.0.0.1:8000/docs` for OpenAPI docs).

### VS Code One-Click Launch

Open this folder in VS Code and press **`F5`** (`Run and Debug` panel) to launch any of the 4 preconfigured profiles:
- `Run FastAPI Server (Uvicorn)`
- `Train NLP Classifier (src.train)`
- `Build Semantic Search Index (src.search)`
- `Run Tests (pytest)`

### Docker

```bash
docker build -t business-document-nlp-search .
docker run --rm -p 8000:8000 business-document-nlp-search
```

## Running Tests

```bash
pytest -v
```

Latest verified run: **36 / 36 tests passed** covering data integrity, zero cleaned train/test overlap, stop-word preservation, CV selection discipline, probability calibration (ECE `< 0.05`), OOV uniform fallback, semantic search relevance, latency budgets, strict `422` validation, `NaN`/`Infinity` handling, CORS restrictions, and jargon-free UI checks.
