"""Train, cross-validate, select, evaluate, and explain NLP ticket classifiers.

Splits data strictly via stratified 80/20 hold-out before fitting any TF-IDF
vocabulary or model. Selects the winning classifier strictly by 5-fold
Stratified CV Macro-F1 to handle real-world department imbalance fairly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC

from src.data_loader import load_tickets
from src.text_pipeline import TextCleaner, build_text_pipeline, build_tfidf_vectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "document_classifier.joblib"
METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
REPORTS_DIR = PROJECT_ROOT / "reports"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

DISPLAY_NAMES: dict[str, str] = {
    "majority_baseline": "Majority Baseline",
    "multinomial_nb": "Multinomial NB",
    "logistic_regression": "Logistic Regression",
    "calibrated_linear_svc": "Calibrated LinearSVC",
}


def build_candidate_models() -> dict[str, Pipeline]:
    """Build 4 full end-to-end NLP pipelines with identical preprocessing."""
    return {
        "majority_baseline": build_text_pipeline(
            DummyClassifier(strategy="most_frequent")
        ),
        "multinomial_nb": build_text_pipeline(MultinomialNB(alpha=0.3)),
        "logistic_regression": build_text_pipeline(
            LogisticRegression(
                alpha=0.35,
                max_iter=1000,
                random_state=RANDOM_STATE,
            )
        ),
        "calibrated_linear_svc": build_text_pipeline(
            CalibratedClassifierCV(
                estimator=LinearSVC(
                    C=1.0,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
                method="sigmoid",
                cv=3,
            )
        ),
    }


def extract_linear_weights(pipeline: Pipeline) -> np.ndarray:
    """Extract (n_classes, n_features) float32 weights for keyword explanations."""
    clf = pipeline.named_steps["clf"]
    if isinstance(clf, CalibratedClassifierCV):
        coefs = [
            np.asarray(cal.estimator.coef_, dtype=np.float32)
            for cal in clf.calibrated_classifiers_
        ]
        return np.mean(coefs, axis=0).astype(np.float32)
    if hasattr(clf, "coef_"):
        return np.asarray(clf.coef_, dtype=np.float32)
    if hasattr(clf, "feature_log_prob_"):
        log_prob = np.asarray(clf.feature_log_prob_, dtype=np.float32)
        return (log_prob - log_prob.mean(axis=0, keepdims=True)).astype(np.float32)
    raise ValueError(f"Unsupported classifier for weight extraction: {type(clf).__name__}")


def _short_dept(name: str) -> str:
    """Shorten long department names slightly for clean chart ticks."""
    return (
        name.replace("Disputes, Fees & Refunds", "Disputes & Fees")
        .replace("Transfers & Deposits", "Transfers & Dep.")
        .replace("Account & Security", "Account & Sec.")
    )


def plot_model_comparison(
    model_results: dict[str, dict[str, float]],
    selected_model: str,
    out_path: Path,
) -> None:
    """Generate a clean light-theme grouped bar chart comparing all 4 models."""
    order = sorted(model_results.keys(), key=lambda k: model_results[k]["cv_macro_f1"])
    labels = [
        f"{DISPLAY_NAMES[k]} (Selected)" if k == selected_model else DISPLAY_NAMES[k]
        for k in order
    ]
    cv_f1 = [model_results[k]["cv_macro_f1"] for k in order]
    test_f1 = [model_results[k]["test_macro_f1"] for k in order]
    test_acc = [model_results[k]["test_accuracy"] for k in order]

    y = np.arange(len(order))
    height = 0.25

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#d1d5db"})
    fig, ax = plt.subplots(figsize=(9.6, 5.2), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    b1 = ax.barh(y + height, cv_f1, height, label="5-Fold CV Macro-F1", color="#111827")
    b2 = ax.barh(y, test_f1, height, label="Test Macro-F1", color="#4b5563")
    b3 = ax.barh(y - height, test_acc, height, label="Test Accuracy", color="#9ca3af")

    for bars in (b1, b2, b3):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.3f}",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#111827",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.5, color="#111827")
    ax.set_xlim(0, 1.09)
    ax.set_xlabel("Score (0.0 to 1.0)", fontsize=9.5, color="#374151")
    ax.set_title(
        "NLP Department Classifier Comparison (Selection: 5-Fold CV Macro-F1)",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
        pad=14,
        loc="left",
    )
    ax.xaxis.grid(True, linestyle="--", alpha=0.45, color="#cbd5e1")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="#ffffff", edgecolor="#e5e7eb", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    classes: list[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save a row-normalized confusion matrix with percentages and raw counts."""
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums
    short_labels = [_short_dept(c) for c in classes]

    fig, ax = plt.subplots(figsize=(8.6, 6.8), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")
    im = ax.imshow(cm_norm, interpolation="nearest", cmap="Greys", vmin=0.0, vmax=1.0)

    cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04)
    cbar.ax.tick_params(labelsize=8.2, colors="#374151")
    cbar.set_label("Row-Normalized Recall", fontsize=8.8, color="#374151")
    cbar.outline.set_edgecolor("#d1d5db")

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(short_labels, rotation=28, ha="right", fontsize=8.8, color="#111827")
    ax.set_yticklabels(short_labels, fontsize=8.8, color="#111827")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            pct = 100.0 * cm_norm[i, j]
            cnt = cm[i, j]
            txt_color = "#ffffff" if cm_norm[i, j] >= 0.55 else "#111827"
            ax.text(
                j,
                i,
                f"{pct:.1f}%\n({cnt})",
                ha="center",
                va="center",
                color=txt_color,
                fontsize=7.8,
                fontweight="bold" if i == j else "normal",
            )

    ax.set_xlabel("Predicted Department", fontsize=9.8, color="#111827", labelpad=8)
    ax.set_ylabel("True Department", fontsize=9.8, color="#111827", labelpad=8)
    ax.set_title(
        f"Test Set Confusion Matrix — {DISPLAY_NAMES.get(model_name, model_name)}",
        fontsize=11.5,
        fontweight="bold",
        color="#111827",
        pad=14,
        loc="left",
    )

    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def plot_top_keywords(
    class_weights: np.ndarray,
    feature_names: np.ndarray,
    classes: list[str],
    model_name: str,
    out_path: Path,
    top_k: int = 8,
) -> None:
    """Save a 2x3 grid of the strongest positive phrases learned per department."""
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 6.8), facecolor="#ffffff")
    axes_flat = axes.ravel()

    for idx, dept in enumerate(classes):
        ax = axes_flat[idx]
        ax.set_facecolor("#ffffff")
        weights = class_weights[idx]
        top_indices = np.argsort(weights)[-top_k:]
        terms = [str(feature_names[i]) for i in top_indices]
        vals = [float(weights[i]) for i in top_indices]

        ax.barh(terms, vals, color="#1f2937", height=0.64)
        ax.set_title(dept, fontsize=9.8, fontweight="bold", color="#111827", loc="left", pad=6)
        ax.tick_params(axis="y", labelsize=8.4, colors="#111827")
        ax.tick_params(axis="x", labelsize=7.8, colors="#4b5563")
        ax.xaxis.grid(True, linestyle="--", alpha=0.4, color="#cbd5e1")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for extra_idx in range(len(classes), len(axes_flat)):
        axes_flat[extra_idx].axis("off")

    fig.suptitle(
        f"Top Predictive Terms per Department — {DISPLAY_NAMES.get(model_name, model_name)} (Training Weights)",
        fontsize=12,
        fontweight="bold",
        color="#111827",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def evaluate_hybrid_retrieval(
    X_train: Any,
    X_test: Any,
    y_train_dept: Any,
    y_test_dept: Any,
    y_train_topic: Any,
    y_test_topic: Any,
    top_k: int = 5,
    weights: tuple[float, ...] = (0.0, 0.25, 0.45, 0.65, 1.0),
) -> dict[str, Any]:
    """Benchmark lexical vs. hybrid vs. SVD retrieval on unseen hold-out queries.

    Fits TF-IDF and 128-dim TruncatedSVD strictly on the 80% training corpus
    and queries with the untouched 20% hold-out tickets (zero data leakage).
    """
    cleaner = TextCleaner()
    corpus_clean = cleaner.transform(X_train)
    query_clean = cleaner.transform(X_test)

    vec = build_tfidf_vectorizer()
    c_tfidf = vec.fit_transform(corpus_clean).astype(np.float32)
    q_tfidf = vec.transform(query_clean).astype(np.float32)

    n_comp = min(128, max(2, c_tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
    norm = Normalizer(copy=False)
    c_svd = norm.fit_transform(svd.fit_transform(c_tfidf).astype(np.float32)).astype(np.float32)
    q_svd = norm.transform(svd.transform(q_tfidf).astype(np.float32)).astype(np.float32)

    c_dept = np.asarray(y_train_dept, dtype=str)
    q_dept = np.asarray(y_test_dept, dtype=str)
    c_topic = np.asarray(y_train_topic, dtype=str)
    q_topic = np.asarray(y_test_topic, dtype=str)

    discounts = 1.0 / np.log2(np.arange(2, top_k + 2, dtype=np.float64))
    ideal_dcg = float(np.sum(discounts))
    n_queries = len(q_dept)
    batch_size = 512

    sweep_results: list[dict[str, Any]] = []
    for w in weights:
        topic_p_sum = 0.0
        topic_mrr_sum = 0.0
        topic_ndcg_sum = 0.0
        topic_hit_sum = 0.0
        dept_p_sum = 0.0
        dept_hit_sum = 0.0

        for start in range(0, n_queries, batch_size):
            end = min(start + batch_size, n_queries)
            lex = (q_tfidf[start:end] @ c_tfidf.T).toarray()
            sem = np.clip(q_svd[start:end] @ c_svd.T, 0.0, 1.0)
            combined = (1.0 - w) * lex + w * sem

            part_idx = np.argpartition(combined, -top_k, axis=1)[:, -top_k:]
            part_scores = np.take_along_axis(combined, part_idx, axis=1)
            order = np.argsort(-part_scores, axis=1)
            top_idx = np.take_along_axis(part_idx, order, axis=1)

            ret_topics = c_topic[top_idx]
            ret_depts = c_dept[top_idx]

            topic_rel = (ret_topics == q_topic[start:end, None]).astype(np.float64)
            dept_rel = (ret_depts == q_dept[start:end, None]).astype(np.float64)

            topic_p_sum += float(topic_rel.mean(axis=1).sum())
            topic_hit_sum += float((topic_rel.sum(axis=1) > 0).sum())
            topic_ndcg_sum += float(((topic_rel * discounts).sum(axis=1) / ideal_dcg).sum())

            first_hit = np.argmax(topic_rel > 0, axis=1)
            has_hit = topic_rel.sum(axis=1) > 0
            rr = np.where(has_hit, 1.0 / (first_hit + 1.0), 0.0)
            topic_mrr_sum += float(rr.sum())

            dept_p_sum += float(dept_rel.mean(axis=1).sum())
            dept_hit_sum += float((dept_rel.sum(axis=1) > 0).sum())

        mode_label = (
            "Lexical TF-IDF Only" if w == 0.0
            else "SVD Semantic Only" if w == 1.0
            else f"Hybrid (w={w:.2f})"
        )
        sweep_results.append(
            {
                "mode": mode_label,
                "semantic_weight": float(w),
                "topic_precision_at_5": round(topic_p_sum / n_queries, 4),
                "topic_mrr_at_5": round(topic_mrr_sum / n_queries, 4),
                "topic_ndcg_at_5": round(topic_ndcg_sum / n_queries, 4),
                "topic_hit_at_5": round(topic_hit_sum / n_queries, 4),
                "dept_precision_at_5": round(dept_p_sum / n_queries, 4),
                "dept_hit_at_5": round(dept_hit_sum / n_queries, 4),
            }
        )

    best_by_ndcg = max(sweep_results, key=lambda r: r["topic_ndcg_at_5"])
    return {
        "corpus_size": int(len(c_dept)),
        "query_count": int(n_queries),
        "top_k": int(top_k),
        "svd_components": int(n_comp),
        "best_by_topic_ndcg_at_5": best_by_ndcg,
        "weight_sweep": sweep_results,
    }


def plot_retrieval_benchmark(retrieval_eval: dict[str, Any], out_path: Path) -> None:
    """Plot 77-topic and 6-department retrieval quality across semantic_weight values."""
    rows = retrieval_eval["weight_sweep"]
    weights = [r["semantic_weight"] for r in rows]
    p5 = [r["topic_precision_at_5"] * 100.0 for r in rows]
    mrr5 = [r["topic_mrr_at_5"] * 100.0 for r in rows]
    ndcg5 = [r["topic_ndcg_at_5"] * 100.0 for r in rows]
    hit5 = [r["topic_hit_at_5"] * 100.0 for r in rows]
    dept_p5 = [r["dept_precision_at_5"] * 100.0 for r in rows]
    dept_hit5 = [r["dept_hit_at_5"] * 100.0 for r in rows]

    fig, (ax_topic, ax_dept) = plt.subplots(1, 2, figsize=(11.8, 4.6))

    ax_topic.plot(weights, hit5, marker="o", linewidth=2.0, color="#14533c", label="Hit@5 (77-Topic)")
    ax_topic.plot(weights, mrr5, marker="s", linewidth=1.9, color="#b4532a", label="MRR@5 (77-Topic)")
    ax_topic.plot(weights, ndcg5, marker="^", linewidth=1.9, color="#111827", label="NDCG@5 (77-Topic)")
    ax_topic.plot(weights, p5, marker="d", linewidth=1.7, linestyle="--", color="#64748b", label="Precision@5 (77-Topic)")
    ax_topic.set_title("Fine-Grained 77-Intent Retrieval vs. Semantic Weight", fontsize=11, fontweight="bold", color="#111827")
    ax_topic.set_xlabel("Semantic Weight (0.0 = TF-IDF Only, 1.0 = SVD Only)")
    ax_topic.set_ylabel("Score (%)")
    ax_topic.set_xticks(weights)
    ax_topic.set_ylim(50, 100)
    ax_topic.legend(loc="lower left", fontsize=8.5)
    ax_topic.grid(alpha=0.3)

    ax_dept.plot(weights, dept_hit5, marker="o", linewidth=2.0, color="#14533c", label="Department Hit@5")
    ax_dept.plot(weights, dept_p5, marker="s", linewidth=2.0, color="#b4532a", label="Department Precision@5")
    ax_dept.axvline(0.45, color="#111827", linestyle=":", linewidth=1.4, label="Production Default (w=0.45)")
    ax_dept.set_title("Department-Level Retrieval (6 Queues, 2,596 Unseen Queries)", fontsize=11, fontweight="bold", color="#111827")
    ax_dept.set_xlabel("Semantic Weight (0.0 = TF-IDF Only, 1.0 = SVD Only)")
    ax_dept.set_ylabel("Score (%)")
    ax_dept.set_xticks(weights)
    ax_dept.set_ylim(75, 101)
    ax_dept.legend(loc="lower left", fontsize=8.5)
    ax_dept.grid(alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)


def train_and_evaluate() -> dict[str, Any]:
    """Run full leak-free training, CV selection, test evaluation, and artifact export."""
    df = load_tickets()
    X = df["text"].astype(str)
    y = df["department"].astype(str)
    topics = df["topic"].astype(str)
    doc_ids = df["doc_id"].astype(str)

    X_train, X_test, y_train, y_test, topic_train, topic_test, _, ids_test = train_test_split(
        X,
        y,
        topics,
        doc_ids,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_models()
    model_results: dict[str, dict[str, float]] = {}
    fitted_models: dict[str, Pipeline] = {}
    test_preds: dict[str, np.ndarray] = {}

    print("=" * 72)
    print("NLP TICKET CLASSIFIER — TRAINING & 5-FOLD STRATIFIED CV")
    print("=" * 72)
    print(f"Total tickets: {len(df):,} | Train: {len(X_train):,} (80%) | Hold-Out Test: {len(X_test):,} (20%)")
    print(f"Departments:   {y.nunique()} | Selection metric: 5-Fold CV Macro-F1")
    print("-" * 72)

    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
            n_jobs=1,
        )
        cv_macro_f1 = float(scores["test_macro_f1"].mean())
        cv_macro_f1_std = float(scores["test_macro_f1"].std())
        cv_accuracy = float(scores["test_accuracy"].mean())

        pipeline.fit(X_train, y_train)
        classes = [str(c) for c in pipeline.classes_]
        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)

        test_macro_f1 = float(f1_score(y_test, preds, average="macro"))
        test_weighted_f1 = float(f1_score(y_test, preds, average="weighted"))
        test_accuracy = float(accuracy_score(y_test, preds))
        test_logloss = float(log_loss(y_test, probs, labels=classes))

        model_results[name] = {
            "cv_macro_f1": round(cv_macro_f1, 4),
            "cv_macro_f1_std": round(cv_macro_f1_std, 4),
            "cv_accuracy": round(cv_accuracy, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "test_weighted_f1": round(test_weighted_f1, 4),
            "test_accuracy": round(test_accuracy, 4),
            "test_log_loss": round(test_logloss, 4),
        }
        fitted_models[name] = pipeline
        test_preds[name] = preds

        print(
            f"  {DISPLAY_NAMES[name]:<22} | CV F1: {cv_macro_f1:.4f} (+/-{cv_macro_f1_std:.4f}) "
            f"| Test F1: {test_macro_f1:.4f} | Acc: {test_accuracy:.4f} | LogLoss: {test_logloss:.4f}"
        )

    # Select winner strictly by cross-validation Macro-F1 (no test-set peeking)
    winner_name = max(
        model_results.keys(),
        key=lambda k: model_results[k]["cv_macro_f1"],
    )
    winner_pipe = fitted_models[winner_name]
    winner_preds = test_preds[winner_name]
    winner_classes = [str(c) for c in winner_pipe.classes_]
    feature_names = winner_pipe.named_steps["tfidf"].get_feature_names_out()
    class_weights = extract_linear_weights(winner_pipe)

    per_class = classification_report(
        y_test,
        winner_preds,
        labels=winner_classes,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_test, winner_preds, labels=winner_classes)

    print("-" * 72)
    print(f"SELECTED WINNER (strictly by CV Macro-F1): {DISPLAY_NAMES[winner_name]}")
    print(f"Hold-Out Test Macro-F1: {model_results[winner_name]['test_macro_f1']:.4f} "
          f"(vs. Baseline {model_results['majority_baseline']['test_macro_f1']:.4f})")
    print(f"Hold-Out Test Accuracy: {model_results[winner_name]['test_accuracy']:.4f} "
          f"(vs. Baseline {model_results['majority_baseline']['test_accuracy']:.4f})")
    print("-" * 72)
    print("Per-Department Test Performance:")
    for dept in winner_classes:
        row = per_class[dept]
        print(
            f"  {dept:<26} P={row['precision']:.3f}  R={row['recall']:.3f}  "
            f"F1={row['f1-score']:.3f}  (n={int(row['support'])})"
        )

    # Quantitative Information Retrieval benchmark (unseen test queries vs train corpus)
    retrieval_eval = evaluate_hybrid_retrieval(
        X_train=X_train,
        X_test=X_test,
        y_train_dept=y_train,
        y_test_dept=y_test,
        y_train_topic=topic_train,
        y_test_topic=topic_test,
        top_k=5,
    )
    print("-" * 72)
    print(f"Hybrid Retrieval Benchmark ({retrieval_eval['query_count']:,} unseen queries vs {retrieval_eval['corpus_size']:,} train docs):")
    for row in retrieval_eval["weight_sweep"]:
        print(
            f"  {row['mode']:<20} | 77-Topic P@5: {row['topic_precision_at_5']:.3f} "
            f"| MRR@5: {row['topic_mrr_at_5']:.3f} | NDCG@5: {row['topic_ndcg_at_5']:.3f} "
            f"| Hit@5: {row['topic_hit_at_5']:.3f} | Dept P@5: {row['dept_precision_at_5']:.3f}"
        )

    # Persist trained model bundle & metrics JSON
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    artifact = {
        "pipeline": winner_pipe,
        "model_name": winner_name,
        "display_name": DISPLAY_NAMES[winner_name],
        "classes": winner_classes,
        "feature_names": feature_names,
        "class_weights": class_weights,
        "test_doc_ids": ids_test.tolist(),
        "metrics_summary": model_results[winner_name],
    }
    joblib.dump(artifact, MODEL_PATH)

    metrics_payload: dict[str, Any] = {
        "dataset": {
            "total_tickets": int(len(df)),
            "train_tickets": int(len(X_train)),
            "test_tickets": int(len(X_test)),
            "num_departments": int(len(winner_classes)),
            "departments": winner_classes,
            "vocabulary_size": int(len(feature_names)),
        },
        "selection_criterion": "5-fold StratifiedKFold CV Macro-F1 (train split only)",
        "selected_model": winner_name,
        "selected_display_name": DISPLAY_NAMES[winner_name],
        "models": model_results,
        "per_class_report": {
            dept: {
                "precision": round(float(per_class[dept]["precision"]), 4),
                "recall": round(float(per_class[dept]["recall"]), 4),
                "f1_score": round(float(per_class[dept]["f1-score"]), 4),
                "support": int(per_class[dept]["support"]),
            }
            for dept in winner_classes
        },
        "confusion_matrix": {
            "labels": winner_classes,
            "matrix": cm.tolist(),
        },
        "retrieval_evaluation": retrieval_eval,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    # Export clean evaluation charts
    plot_model_comparison(model_results, winner_name, REPORTS_DIR / "model_comparison.png")
    plot_confusion_matrix(cm, winner_classes, winner_name, REPORTS_DIR / "confusion_matrix.png")
    plot_top_keywords(class_weights, feature_names, winner_classes, winner_name, REPORTS_DIR / "top_keywords.png")
    plot_retrieval_benchmark(retrieval_eval, REPORTS_DIR / "retrieval_benchmark.png")

    print("-" * 72)
    print(f"Saved model bundle:  {MODEL_PATH}")
    print(f"Saved metrics JSON:  {METRICS_PATH}")
    print(f"Saved charts:        {REPORTS_DIR / 'model_comparison.png'}")
    print(f"                     {REPORTS_DIR / 'confusion_matrix.png'}")
    print(f"                     {REPORTS_DIR / 'top_keywords.png'}")
    print("=" * 72)

    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
