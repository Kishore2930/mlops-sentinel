"""Comprehensive unit and integration tests for MLOps Sentinel."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request

from mlops_sentinel.drift import analyze_drift, compute_ks_statistic, compute_psi
from mlops_sentinel.model import (
    FEATURE_NAMES,
    generate_churn_dataset,
    predict_one,
    stratified_split,
    train_logistic_regression,
)
from mlops_sentinel.registry import ModelRegistry
from mlops_sentinel.server import create_server


class TestMLAndDrift(unittest.TestCase):
    def test_training_achieves_strong_metrics(self) -> None:
        rows = generate_churn_dataset(n_samples=1000, seed=42)
        train_rows, test_rows = stratified_split(rows, test_ratio=0.2, seed=42)
        artifact = train_logistic_regression(train_rows, test_rows)
        metrics = artifact["metrics"]
        self.assertGreaterEqual(metrics["f1_score"], 0.72)
        self.assertGreaterEqual(metrics["roc_auc"], 0.80)

        pred = predict_one(
            artifact,
            {
                "tenure_months": 3,
                "monthly_charges": 105.0,
                "support_tickets": 6,
                "contract_type": 0,
                "usage_drop_pct": 70.0,
            },
        )
        self.assertEqual(pred["label"], "churn")
        self.assertGreater(pred["probability"], 0.6)

    def test_drift_detection_separates_stable_and_shifted(self) -> None:
        base_rows = generate_churn_dataset(n_samples=600, seed=1, drift_strength=0.0)
        train_rows, test_rows = stratified_split(base_rows, test_ratio=0.2, seed=1)
        artifact = train_logistic_regression(train_rows, test_rows)

        stable_obs = [{f: r[f] for f in FEATURE_NAMES} for r in generate_churn_dataset(200, seed=2, drift_strength=0.0)]
        stable_report = analyze_drift(artifact["baseline_stats"], stable_obs)
        self.assertEqual(stable_report["status"], "ok")

        shifted_obs = [{f: r[f] for f in FEATURE_NAMES} for r in generate_churn_dataset(200, seed=3, drift_strength=1.5)]
        shifted_report = analyze_drift(artifact["baseline_stats"], shifted_obs)
        self.assertEqual(shifted_report["status"], "critical")
        self.assertGreaterEqual(len(shifted_report["drifted_features"]), 1)

    def test_ks_and_psi_primitives(self) -> None:
        self.assertEqual(compute_ks_statistic([1, 2, 3], [1, 2, 3]), 0.0)
        self.assertGreater(compute_ks_statistic([1, 2, 3], [10, 20, 30]), 0.9)
        self.assertEqual(compute_psi([5.0], [0.5, 0.5], [1.0, 2.0, 8.0, 9.0]), 0.0)


class TestRegistryAndServer(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.registry_dir = self.tmpdir.name
        rows = generate_churn_dataset(n_samples=600, seed=10)
        tr, te = stratified_split(rows, test_ratio=0.2, seed=10)
        self.artifact = train_logistic_regression(tr, te)
        self.reg = ModelRegistry(self.registry_dir)
        self.reg.register(self.artifact, version="v1.0.0", promote_to="active")
        self.reg.register(self.artifact, version="v2.0.0", promote_to="canary")

        self.server, self.state = create_server(host="127.0.0.1", port=0, registry_dir=self.registry_dir)
        self.port = self.server.server_address[1]
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _req(self, method: str, path: str, payload: dict | None = None, headers: dict | None = None):
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json", **(headers or {})},
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, resp.read().decode("utf-8")
        except urllib.error.HTTPError as err:
            return err.code, err.read().decode("utf-8")

    def test_canary_override_promote_and_rollback(self) -> None:
        sample = {
            "features": {
                "tenure_months": 12,
                "monthly_charges": 75.0,
                "support_tickets": 2,
                "contract_type": 0,
                "usage_drop_pct": 35.0,
            }
        }
        status, body = self._req("POST", "/predict", sample, headers={"X-Model-Stage": "canary"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["model_version"], "v2.0.0")

        status, body = self._req("POST", "/models/promote", {"version": "v2.0.0", "stage": "active"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["active_version"], "v2.0.0")

        status, body = self._req("POST", "/models/rollback", {})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["active_version"], "v1.0.0")

    def test_metrics_and_dashboard(self) -> None:
        self._req("POST", "/predict", {
            "tenure_months": 5, "monthly_charges": 90, "support_tickets": 4,
            "contract_type": 0, "usage_drop_pct": 55,
        })
        self._req("POST", "/drift/check", {})

        status, metrics = self._req("GET", "/metrics")
        self.assertEqual(status, 200)
        self.assertIn("mlops_model_predictions_total", metrics)
        self.assertIn("mlops_data_drift_psi", metrics)

        status, html = self._req("GET", "/dashboard")
        self.assertEqual(status, 200)
        self.assertIn("MLOps Sentinel", html)

    def test_sha256_integrity_protection(self) -> None:
        model_file = self.reg.root_dir / "model_v1.0.0.json"
        model_file.write_text(model_file.read_text(encoding="utf-8") + " ", encoding="utf-8")
        fresh_reg = ModelRegistry(self.registry_dir)
        with self.assertRaises(RuntimeError):
            fresh_reg.load_artifact("v1.0.0")


if __name__ == "__main__":
    unittest.main()
