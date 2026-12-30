# Business Document Classifier & Semantic Search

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

## Benchmarks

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

## Practical Issues Caught During Testing

- **Default stop words killed `"top up"`:** scikit-learn's `ENGLISH_STOP_WORDS` strips `"top"`, `"up"`, `"not"`, `"bill"`, and `"amount"`. Preserving 25 domain/negation words brought `"top"` into the top 5 predictive terms for *Transfers & Deposits*.
- **Contraction duplicates across splits:** Raw deduplication missed 9 contraction pairs (`"didn't"` vs. `"did not"`, `"top-up"` vs. `"top up"`). Switching deduplication to the post-cleaning `clean_text()` key eliminated all train/test cleaned overlap (`0`).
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

Endpoints: `GET /`, `GET /health`, `GET /categories`, `POST /classify`, `POST /classify/batch`, `POST /search`, `GET /docs`.

Docker:

```bash
docker build -t business-document-nlp-search .
docker run --rm -p 8000:8000 business-document-nlp-search
```

Run tests (`36 / 36` passing):

```bash
pytest -v
```
