# Business Document Classifier & Semantic Search

[![CI](https://github.com/mubeenmukhtar/business-document-nlp-search/actions/workflows/ci.yml/badge.svg)](https://github.com/mubeenmukhtar/business-document-nlp-search/actions/workflows/ci.yml)

Support ticket routing and hybrid semantic search built on **PolyAI Banking77** (ACL 2020), a public dataset of 13,083 human-authored online banking customer inquiries across 77 intents, mapped into 6 operational support departments.

Given an incoming customer message, the service predicts the right department, returns a calibrated confidence score and the key phrases driving the prediction, and pulls up similar historical tickets using hybrid TF-IDF + 128-dim `TruncatedSVD` cosine retrieval.

## Dataset & Department Breakdown

After removing 9 short (`< 3`-word) rows and deduplicating on the cleaned text key (`98` duplicate rows removed, including `42` cross-split duplicates), **12,976 unique tickets** remain (`10,380` train / `2,596` unseen test, zero cleaned-text overlap):

| Department | Tickets | Share |
|---|---:|---:|
| Card Services | 3,479 | 26.8% |
| Transfers & Deposits | 3,309 | 25.5% |
| Disputes, Fees & Refunds | 2,400 | 18.5% |
| Account & Security | 1,518 | 11.7% |
| Foreign Exchange | 1,215 | 9.4% |
| Cash & ATM | 1,055 | 8.1% |

## Classification Benchmarks

Because the largest department is more than 3x the smallest, models were selected by **5-fold Stratified CV Macro-F1** on the 80% training split only.

| Model | 5-Fold CV Macro-F1 | Test Macro-F1 | Test Accuracy | Test Log Loss |
|---|---:|---:|---:|---:|
| **Calibrated LinearSVC (selected)** | **0.9518 (±0.0010)** | **0.9585** | **95.92%** | **0.1576** |
| Logistic Regression | 0.9480 (±0.0019) | 0.9546 | 95.57% | 0.1994 |
| Multinomial NB | 0.9290 (±0.0017) | 0.9370 | 94.07% | 0.2160 |
| Majority Baseline | 0.0705 (±0.0000) | 0.0705 | 26.81% | 26.3802 |

- **Calibration:** Top-1 Expected Calibration Error (**ECE**) = `0.0262` on the unseen test set.
- **Per-department F1:** Ranges from `0.941` (*Disputes, Fees & Refunds*) and `0.945` (*Cash & ATM*) up to `0.969` (*Foreign Exchange*).
- **Latency:** `16.4 ms` avg top-5 hybrid search (`9.53 MB` compressed index) and `24.5 ms` avg classification + phrase explanations + 3 similar cases.

![Model Comparison](reports/model_comparison.png)

![Confusion Matrix](reports/confusion_matrix.png)

![Top Predictive Terms](reports/top_keywords.png)

## Hybrid Retrieval Evaluation

To verify that combining sparse TF-IDF and dense 128-dim SVD actually improves search over either method alone, `src/train.py` fits the search index strictly on the `10,380` training tickets and evaluates top-5 retrieval across all `2,596` unseen test queries on both fine-grained 77-intent relevance and 6-department relevance:

| Retrieval Mode (`semantic_weight`) | 77-Topic P@5 | 77-Topic MRR@5 | 77-Topic NDCG@5 | 77-Topic Hit@5 | Dept P@5 |
|---|---:|---:|---:|---:|---:|
| Lexical TF-IDF Only (`0.00`) | 0.671 | 0.808 | 0.688 | 0.902 | 0.860 |
| Hybrid (`0.25`) | 0.695 | 0.822 | 0.711 | 0.909 | 0.878 |
| **Hybrid (`0.45`, Production Default)** | **0.703** | **0.830** | **0.720** | **0.910** | **0.887** |
| Hybrid (`0.65`) | 0.696 | 0.826 | 0.714 | 0.904 | 0.885 |
| SVD Semantic Only (`1.00`) | 0.675 | 0.802 | 0.693 | 0.884 | 0.876 |

Hybrid retrieval (`w=0.45`) outperforms both pure lexical TF-IDF (`+3.2 pts` NDCG@5, `+2.7 pts` Dept P@5) and pure SVD (`+2.7 pts` NDCG@5, `+2.6 pts` Hit@5) on every metric.

![Hybrid Retrieval Benchmark](reports/retrieval_benchmark.png)

## Practical Issues Caught During Testing

- **Default stop words killed `"top up"`:** scikit-learn's `ENGLISH_STOP_WORDS` strips `"top"`, `"up"`, `"not"`, `"bill"`, and `"amount"`. Preserving 25 domain/negation words brought `"top"` into the top 5 predictive terms for *Transfers & Deposits*.
- **Contraction duplicates across splits:** Raw deduplication missed 9 contraction pairs (`"didn't"` vs. `"did not"`, `"top-up"` vs. `"top up"`). Switching deduplication to the post-cleaning `clean_text()` key eliminated all train/test cleaned overlap (`0`).
- **Verbatim self-matches in `similar_tickets`:** When routing a ticket that already appeared in the archive, `/classify` originally echoed the same ticket back at `100%` similarity. Enabling `exclude_exact_match=True` inside `classify()` filters out exact cleaned-text matches so agents always see distinct historical precedents (while direct `/search` queries still return exact matches).
- **Gibberish & punctuation inputs:** Pure out-of-vocabulary strings initially returned a `41%` prior guess for *Card Services*. Validation now rejects non-alphabetic payloads (`422`), and pure OOV text returns a uniform `16.7%` `Low` confidence response instead.

## Running Locally & Tests

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Optional: rebuild data, classifier, and search index
python -m src.data_loader
python -m src.train
python -m src.search

# Start server (or press F5 in VS Code)
uvicorn src.api:app --reload
```

Endpoints: `GET /`, `GET /health`, `GET /categories`, `POST /classify`, `POST /classify/batch`, `POST /search`, `GET /docs`. Every response includes `X-Request-ID` and `X-Process-Time-Ms` telemetry headers backed by structured JSON request logging.

Docker (runs as non-root `appuser`):

```bash
docker build -t business-document-nlp-search .
docker run --rm -p 8000:8000 business-document-nlp-search
```

Run tests (`41 / 41` passing, also run automatically via GitHub Actions on every push/PR to `main`):

```bash
pytest -v
```
