"""Pure-Python logistic regression trainer, feature scaler, and evaluator.

Designed with zero external dependencies so the entire training, evaluation,
and serving pipeline runs identically on any Python 3.11+ environment.
"""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path
from typing import Any

FEATURE_NAMES: tuple[str, ...] = (
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "contract_type",
    "usage_drop_pct",
)
TARGET_NAME = "churned"


def sigmoid(z: float) -> float:
    if z >= 0:
        exp_neg = math.exp(-min(z, 500.0))
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(max(z, -500.0))
    return exp_pos / (1.0 + exp_pos)


def generate_churn_dataset(
    n_samples: int = 1200,
    seed: int = 42,
    drift_strength: float = 0.0,
) -> list[dict[str, float]]:
    """Generate a realistic synthetic customer churn dataset.

    Args:
        n_samples: Number of customer rows to generate.
        seed: Random seed for reproducibility.
        drift_strength: 0.0 = baseline distribution; >0 injects realistic
            covariate shift (higher charges, more tickets, sharper usage drops).
    """
    rng = random.Random(seed)
    rows: list[dict[str, float]] = []

    for _ in range(n_samples):
        tenure = max(1.0, min(72.0, rng.gauss(28.0 - 8.0 * drift_strength, 16.0)))
        charges = max(20.0, min(140.0, rng.gauss(65.0 + 22.0 * drift_strength, 20.0)))
        tickets = float(max(0, int(round(rng.expovariate(1.0 / (1.8 + 2.2 * drift_strength))))))
        # 0 = month-to-month, 1 = one-year, 2 = two-year
        p_m2m = min(0.85, 0.52 + 0.18 * drift_strength)
        u = rng.random()
        contract = 0.0 if u < p_m2m else (1.0 if u < p_m2m + (1.0 - p_m2m) * 0.55 else 2.0)
        usage_drop = max(0.0, min(100.0, rng.gauss(22.0 + 26.0 * drift_strength, 15.0)))

        # Ground-truth log-odds for churn
        logit = (
            -1.45
            - 0.055 * tenure
            + 0.028 * charges
            + 0.52 * tickets
            - 0.95 * contract
            + 0.042 * usage_drop
            + rng.gauss(0.0, 0.65)
        )
        prob = sigmoid(logit)
        churned = 1.0 if rng.random() < prob else 0.0

        rows.append(
            {
                "tenure_months": round(tenure, 2),
                "monthly_charges": round(charges, 2),
                "support_tickets": tickets,
                "contract_type": contract,
                "usage_drop_pct": round(usage_drop, 2),
                TARGET_NAME: churned,
            }
        )
    return rows


def save_dataset_csv(rows: list[dict[str, float]], path: str | Path) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(FEATURE_NAMES) + [TARGET_NAME]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return out_path


def load_dataset_csv(path: str | Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: float(row[k]) for k in (*FEATURE_NAMES, TARGET_NAME)})
    return rows


def stratified_split(
    rows: list[dict[str, float]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    rng = random.Random(seed)
    positives = [r for r in rows if r[TARGET_NAME] == 1.0]
    negatives = [r for r in rows if r[TARGET_NAME] == 0.0]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    n_pos_test = max(1, int(len(positives) * test_ratio))
    n_neg_test = max(1, int(len(negatives) * test_ratio))

    test_rows = positives[:n_pos_test] + negatives[:n_neg_test]
    train_rows = positives[n_pos_test:] + negatives[n_neg_test:]
    rng.shuffle(test_rows)
    rng.shuffle(train_rows)
    return train_rows, test_rows


def _compute_scaler(rows: list[dict[str, float]]) -> tuple[list[float], list[float]]:
    n = len(rows)
    means: list[float] = []
    stds: list[float] = []
    for feat in FEATURE_NAMES:
        vals = [r[feat] for r in rows]
        mu = sum(vals) / n
        var = sum((v - mu) ** 2 for v in vals) / max(1, n)
        std = math.sqrt(var) or 1.0
        means.append(mu)
        stds.append(std)
    return means, stds


def _transform(row: dict[str, float], means: list[float], stds: list[float]) -> list[float]:
    return [(float(row[feat]) - means[i]) / stds[i] for i, feat in enumerate(FEATURE_NAMES)]


def _compute_histogram_edges(values: list[float], n_bins: int = 10) -> tuple[list[float], list[float]]:
    """Build quantile-based bin edges and baseline proportions for PSI calculation."""
    sorted_vals = sorted(values)
    n = len(sorted_vals)
    edges: list[float] = []
    for i in range(1, n_bins):
        idx = min(n - 1, int(round(i * (n - 1) / n_bins)))
        edges.append(sorted_vals[idx])
    # Deduplicate strictly increasing edges
    unique_edges = sorted(set(edges))
    n_actual_bins = len(unique_edges) + 1
    counts = [0] * n_actual_bins
    for v in sorted_vals:
        placed = False
        for i, e in enumerate(unique_edges):
            if v <= e:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    props = [round(c / max(1, n), 6) for c in counts]
    return [round(e, 6) for e in unique_edges], props


def compute_roc_auc(y_true: list[int], y_scores: list[float]) -> float:
    """Compute ROC-AUC using the Mann-Whitney U rank-sum formulation."""
    paired = sorted(zip(y_scores, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5

    rank_sum_pos = 0.0
    i = 0
    while i < len(paired):
        j = i
        while j < len(paired) and paired[j][0] == paired[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        pos_in_group = sum(label for _, label in paired[i:j])
        rank_sum_pos += pos_in_group * avg_rank
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1)) / 2.0
    return u_stat / (n_pos * n_neg)


def evaluate_predictions(y_true: list[int], y_scores: list[float], threshold: float = 0.5) -> dict[str, float]:
    tp = fp = tn = fn = 0
    for truth, score in zip(y_true, y_scores):
        pred = 1 if score >= threshold else 0
        if truth == 1 and pred == 1:
            tp += 1
        elif truth == 0 and pred == 1:
            fp += 1
        elif truth == 0 and pred == 0:
            tn += 1
        else:
            fn += 1

    total = max(1, len(y_true))
    accuracy = (tp + tn) / total
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = (2 * precision * recall) / max(1e-12, precision + recall)
    auc = compute_roc_auc(y_true, y_scores)
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
    }


def train_logistic_regression(
    train_rows: list[dict[str, float]],
    test_rows: list[dict[str, float]],
    learning_rate: float = 0.15,
    epochs: int = 350,
    l2_reg: float = 0.01,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Train a standardized L2-regularized logistic regression classifier."""
    means, stds = _compute_scaler(train_rows)
    x_train = [_transform(r, means, stds) for r in train_rows]
    y_train = [int(r[TARGET_NAME]) for r in train_rows]
    n_features = len(FEATURE_NAMES)
    n_samples = len(x_train)

    weights = [0.0] * n_features
    bias = 0.0

    for _ in range(epochs):
        grad_w = [0.0] * n_features
        grad_b = 0.0
        for x, y in zip(x_train, y_train):
            z = sum(w * xi for w, xi in zip(weights, x)) + bias
            err = sigmoid(z) - y
            for j in range(n_features):
                grad_w[j] += err * x[j]
            grad_b += err
        for j in range(n_features):
            grad_w[j] = (grad_w[j] / n_samples) + l2_reg * weights[j]
            weights[j] -= learning_rate * grad_w[j]
        bias -= learning_rate * (grad_b / n_samples)

    test_scores = [
        sigmoid(sum(w * xi for w, xi in zip(weights, _transform(r, means, stds))) + bias)
        for r in test_rows
    ]
    y_test = [int(r[TARGET_NAME]) for r in test_rows]
    metrics = evaluate_predictions(y_test, test_scores, threshold=threshold)

    # Save training baseline statistics for real-time PSI & KS drift monitoring
    baseline_stats: dict[str, dict[str, Any]] = {}
    for feat in FEATURE_NAMES:
        vals = [r[feat] for r in train_rows]
        edges, props = _compute_histogram_edges(vals, n_bins=10)
        baseline_stats[feat] = {
            "mean": round(sum(vals) / len(vals), 4),
            "min": round(min(vals), 4),
            "max": round(max(vals), 4),
            "edges": edges,
            "proportions": props,
            # Store sorted sample quantiles (20 points) for lightweight KS approximation
            "sample": [round(sorted(vals)[int(i * (len(vals) - 1) / 49)], 4) for i in range(50)],
        }

    return {
        "algorithm": "logistic_regression_l2",
        "feature_names": list(FEATURE_NAMES),
        "scaler": {
            "means": [round(m, 6) for m in means],
            "stds": [round(s, 6) for s in stds],
        },
        "weights": [round(w, 6) for w in weights],
        "bias": round(bias, 6),
        "threshold": threshold,
        "hyperparameters": {
            "learning_rate": learning_rate,
            "epochs": epochs,
            "l2_reg": l2_reg,
        },
        "train_samples": len(train_rows),
        "test_samples": len(test_rows),
        "metrics": metrics,
        "baseline_stats": baseline_stats,
    }


def predict_one(artifact: dict[str, Any], features: dict[str, float]) -> dict[str, Any]:
    """Run inference on a single feature dictionary using a persisted model artifact."""
    names: list[str] = artifact["feature_names"]
    means: list[float] = artifact["scaler"]["means"]
    stds: list[float] = artifact["scaler"]["stds"]
    weights: list[float] = artifact["weights"]
    bias: float = artifact["bias"]
    threshold: float = artifact.get("threshold", 0.5)

    missing = [f for f in names if f not in features]
    if missing:
        raise ValueError(f"Missing required features: {', '.join(missing)}")

    z = bias
    for i, feat in enumerate(names):
        val = float(features[feat])
        scaled = (val - means[i]) / (stds[i] or 1.0)
        z += weights[i] * scaled

    prob = sigmoid(z)
    pred = 1 if prob >= threshold else 0
    return {
        "prediction": pred,
        "label": "churn" if pred == 1 else "retain",
        "probability": round(prob, 4),
    }
