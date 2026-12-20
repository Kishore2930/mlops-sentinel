"""Simulate live normal or drifted inference traffic and print the PSI/KS drift report."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request

from mlops_sentinel.model import FEATURE_NAMES, generate_churn_dataset


def main() -> int:
    parser = argparse.ArgumentParser(description="Send synthetic traffic to MLOps Sentinel")
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--drift-strength", type=float, default=1.2)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()

    base = args.url.rstrip("/")
    rows = generate_churn_dataset(n_samples=args.samples, seed=args.seed, drift_strength=args.drift_strength)
    for row in rows:
        payload = json.dumps({"features": {f: row[f] for f in FEATURE_NAMES}}).encode("utf-8")
        req = urllib.request.Request(
            f"{base}/predict",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5):
            pass

    req = urllib.request.Request(f"{base}/drift/check", data=b"{}", method="POST")
    with urllib.request.urlopen(req, timeout=5) as resp:
        report = json.loads(resp.read().decode("utf-8"))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
