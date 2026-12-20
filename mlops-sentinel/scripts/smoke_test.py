"""End-to-end automated smoke test for MLOps Sentinel deployments."""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request


def wait_for_ready(base: str, retries: int, delay: float) -> None:
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(f"{base}/ready", timeout=3) as resp:
                if resp.status == 200:
                    print(f"[PASS] /ready OK on attempt {attempt}")
                    return
        except (urllib.error.URLError, TimeoutError) as exc:
            if attempt == retries:
                raise RuntimeError(f"Server not ready after {retries} attempts: {exc}") from exc
            time.sleep(delay)


def _post(url: str, payload: dict, headers: dict[str, str] | None = None) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **(headers or {})},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--retries", type=int, default=15)
    parser.add_argument("--delay", type=float, default=0.3)
    args = parser.parse_args()
    base = args.url.rstrip("/")

    wait_for_ready(base, args.retries, args.delay)

    pred = _post(
        f"{base}/predict",
        {
            "features": {
                "tenure_months": 6,
                "monthly_charges": 98.5,
                "support_tickets": 5,
                "contract_type": 0,
                "usage_drop_pct": 62.0,
            }
        },
    )
    assert "probability" in pred and pred["label"] in {"churn", "retain"}
    print(f"[PASS] /predict -> {pred['label']} (p={pred['probability']}, model={pred['model_version']})")

    drift = _post(f"{base}/drift/check", {})
    assert "status" in drift and "max_psi" in drift
    print(f"[PASS] /drift/check -> status={drift['status']}, max_psi={drift['max_psi']}")

    with urllib.request.urlopen(f"{base}/metrics", timeout=5) as resp:
        metrics = resp.read().decode("utf-8")
        assert "mlops_model_predictions_total" in metrics
        assert "mlops_data_drift_psi" in metrics
    print("[PASS] /metrics exposes Prometheus gauges and counters")

    with urllib.request.urlopen(f"{base}/dashboard", timeout=5) as resp:
        html = resp.read().decode("utf-8")
        assert "MLOps Sentinel" in html
    print("[PASS] /dashboard serves live observability UI")

    print("All MLOps Sentinel smoke tests passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
