"""Automated Continuous Training (CT) pipeline with quality gate & champion-challenger promotion."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlops_sentinel.model import (
    generate_churn_dataset,
    save_dataset_csv,
    stratified_split,
    train_logistic_regression,
)
from mlops_sentinel.registry import ModelRegistry


def run_pipeline(
    registry_dir: str = "registry",
    data_path: str = "data/churn_train.csv",
    n_samples: int = 1200,
    seed: int = 42,
    drift_strength: float = 0.0,
    min_f1: float = 0.72,
    min_auc: float = 0.78,
    promote_to: str = "active",
    version: str | None = None,
) -> dict:
    rows = generate_churn_dataset(n_samples=n_samples, seed=seed, drift_strength=drift_strength)
    saved_csv = save_dataset_csv(rows, data_path)
    train_rows, test_rows = stratified_split(rows, test_ratio=0.2, seed=seed)

    artifact = train_logistic_regression(train_rows, test_rows)
    metrics = artifact["metrics"]

    passed_gate = metrics["f1_score"] >= min_f1 and metrics["roc_auc"] >= min_auc
    result = {
        "dataset_path": str(saved_csv),
        "samples": len(rows),
        "metrics": metrics,
        "quality_gate": {
            "min_f1": min_f1,
            "min_auc": min_auc,
            "passed": passed_gate,
        },
        "registered": False,
    }

    if not passed_gate:
        print(json.dumps(result, indent=2))
        return result

    registry = ModelRegistry(registry_dir)
    entry = registry.register(artifact, version=version, promote_to=promote_to)
    result["registered"] = True
    result["model_entry"] = entry
    print(json.dumps(result, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Run MLOps Sentinel training & registration pipeline")
    parser.add_argument("--registry-dir", default="registry")
    parser.add_argument("--data-path", default="data/churn_train.csv")
    parser.add_argument("--samples", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--drift-strength", type=float, default=0.0)
    parser.add_argument("--min-f1", type=float, default=0.72)
    parser.add_argument("--min-auc", type=float, default=0.78)
    parser.add_argument("--promote-to", choices=["active", "canary", "archived"], default="active")
    parser.add_argument("--version", default=None)
    args = parser.parse_args()

    out = run_pipeline(
        registry_dir=args.registry_dir,
        data_path=args.data_path,
        n_samples=args.samples,
        seed=args.seed,
        drift_strength=args.drift_strength,
        min_f1=args.min_f1,
        min_auc=args.min_auc,
        promote_to=None if args.promote_to == "archived" else args.promote_to,
        version=args.version,
    )
    return 0 if out["quality_gate"]["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
