"""Data drift monitoring using Population Stability Index (PSI) and two-sample KS test."""

from __future__ import annotations

import math
from typing import Any

PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25


def compute_psi(edges: list[float], baseline_props: list[float], current_values: list[float]) -> float:
    """Compute Population Stability Index between baseline bins and observed values."""
    if not current_values:
        return 0.0
    eps = 1e-6
    n_bins = len(edges) + 1
    counts = [0] * n_bins
    for v in current_values:
        placed = False
        for i, e in enumerate(edges):
            if v <= e:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
    n = len(current_values)
    psi = 0.0
    for i in range(n_bins):
        expected = max(baseline_props[i], eps)
        actual = max(counts[i] / n, eps)
        psi += (actual - expected) * math.log(actual / expected)
    return round(psi, 4)


def compute_ks_statistic(sample_a: list[float], sample_b: list[float]) -> float:
    """Compute the two-sample Kolmogorov-Smirnov statistic D with proper tie handling."""
    if not sample_a or not sample_b:
        return 0.0
    a = sorted(sample_a)
    b = sorted(sample_b)
    n_a, n_b = len(a), len(b)
    i = j = 0
    max_diff = 0.0
    while i < n_a and j < n_b:
        val = min(a[i], b[j])
        while i < n_a and a[i] == val:
            i += 1
        while j < n_b and b[j] == val:
            j += 1
        diff = abs(i / n_a - j / n_b)
        if diff > max_diff:
            max_diff = diff
    return round(max_diff, 4)


def analyze_drift(
    baseline_stats: dict[str, dict[str, Any]],
    recent_observations: list[dict[str, float]],
    warning_threshold: float = PSI_WARNING_THRESHOLD,
    critical_threshold: float = PSI_CRITICAL_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate feature-level PSI and KS drift across recent production payloads."""
    if not recent_observations:
        return {
            "status": "no_data",
            "samples_analyzed": 0,
            "max_psi": 0.0,
            "drifted_features": [],
            "features": {},
            "recommendation": "Send prediction traffic before running drift detection.",
        }

    feature_reports: dict[str, dict[str, Any]] = {}
    drifted_features: list[str] = []
    overall_status = "ok"
    max_psi = 0.0

    for feat, stats in baseline_stats.items():
        vals = [float(obs[feat]) for obs in recent_observations if feat in obs]
        if not vals:
            continue
        psi = compute_psi(stats["edges"], stats["proportions"], vals)
        ks = compute_ks_statistic(stats["sample"], vals)
        max_psi = max(max_psi, psi)

        if psi >= critical_threshold:
            severity = "critical"
            overall_status = "critical"
            drifted_features.append(feat)
        elif psi >= warning_threshold:
            severity = "warning"
            if overall_status == "ok":
                overall_status = "warning"
            drifted_features.append(feat)
        else:
            severity = "ok"

        feature_reports[feat] = {
            "psi": psi,
            "ks_statistic": ks,
            "baseline_mean": stats["mean"],
            "current_mean": round(sum(vals) / len(vals), 4),
            "severity": severity,
        }

    if overall_status == "critical":
        recommendation = "Trigger automated retraining pipeline (scripts/retrain_pipeline.py) and canary evaluation."
    elif overall_status == "warning":
        recommendation = "Monitor closely and collect additional labeled feedback."
    else:
        recommendation = "Feature distributions are stable; no action required."

    return {
        "status": overall_status,
        "samples_analyzed": len(recent_observations),
        "max_psi": round(max_psi, 4),
        "drifted_features": drifted_features,
        "features": feature_reports,
        "recommendation": recommendation,
    }
