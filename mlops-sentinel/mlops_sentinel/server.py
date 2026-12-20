"""MLOps Sentinel serving API with canary routing, drift monitoring, Prometheus metrics, and live dashboard."""

from __future__ import annotations

import collections
import json
import os
import random
import threading
import time
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

from mlops_sentinel import __version__
from mlops_sentinel.drift import analyze_drift
from mlops_sentinel.model import FEATURE_NAMES, predict_one
from mlops_sentinel.registry import ModelRegistry

APP_NAME = "mlops-sentinel"
ENVIRONMENT = os.getenv("APP_ENV", "development")

DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>MLOps Sentinel — Live Control Plane</title>
<style>
  :root { --bg:#0b1020; --panel:#131b31; --line:#24304f; --text:#e8edf8; --muted:#93a4c7; --ok:#22c55e; --warn:#f59e0b; --crit:#ef4444; --accent:#38bdf8; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { background:var(--bg); color:var(--text); font:14px/1.5 system-ui,-apple-system,sans-serif; padding:28px; }
  .wrap { max-width:1040px; margin:0 auto; }
  header { display:flex; justify-content:space-between; align-items:center; margin-bottom:24px; }
  h1 { font-size:22px; letter-spacing:-0.02em; }
  .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#152b22; color:var(--ok); border:1px solid #1f5c3a; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:16px; }
  .label { color:var(--muted); font-size:12px; text-transform:uppercase; letter-spacing:0.06em; }
  .val { font-size:26px; font-weight:700; margin-top:4px; color:var(--accent); }
  table { width:100%; border-collapse:collapse; margin-top:10px; }
  th, td { text-align:left; padding:10px 8px; border-bottom:1px solid var(--line); font-size:13px; }
  th { color:var(--muted); font-weight:600; }
  .bar-bg { width:100%; height:8px; background:#0f1628; border-radius:99px; overflow:hidden; }
  .bar-fill { height:100%; border-radius:99px; transition:width .3s ease; }
  .pill { display:inline-block; padding:2px 8px; border-radius:99px; font-size:11px; font-weight:600; text-transform:uppercase; }
  .pill-active { background:#112f23; color:var(--ok); }
  .pill-canary { background:#33260f; color:var(--warn); }
  .pill-archived { background:#1e263d; color:var(--muted); }
  button { background:#1d4ed8; color:#fff; border:0; border-radius:8px; padding:8px 14px; cursor:pointer; font-weight:600; }
  button:hover { background:#2563eb; }
  .muted { color:var(--muted); font-size:12px; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>MLOps Sentinel</h1>
      <div class="muted">Real-time Model Registry, Canary Serving &amp; Drift Control Plane</div>
    </div>
    <span class="badge" id="status-badge">LIVE</span>
  </header>

  <div class="grid">
    <div class="card"><div class="label">Active Model</div><div class="val" id="active-model">—</div></div>
    <div class="card"><div class="label">Canary Model</div><div class="val" id="canary-model">—</div></div>
    <div class="card"><div class="label">Canary Traffic</div><div class="val" id="canary-ratio">0%</div></div>
    <div class="card"><div class="label">Drift Status (Max PSI)</div><div class="val" id="drift-status">—</div></div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <div style="display:flex;justify-content:space-between;align-items:center;">
      <strong>Registered Model Versions</strong>
      <button onclick="refresh()">Refresh</button>
    </div>
    <table>
      <thead><tr><th>Version</th><th>Stage</th><th>Accuracy</th><th>F1-Score</th><th>ROC-AUC</th><th>Registered</th></tr></thead>
      <tbody id="models-body"></tbody>
    </table>
  </div>

  <div class="card">
    <strong>Feature Drift Monitor (PSI vs. Training Baseline)</strong>
    <table>
      <thead><tr><th>Feature</th><th>PSI</th><th>KS Stat</th><th>Baseline Mean</th><th>Live Mean</th><th style="width:28%;">Drift Magnitude</th></tr></thead>
      <tbody id="drift-body"></tbody>
    </table>
    <div class="muted" id="drift-rec">Waiting for traffic…</div>
  </div>
</div>
<script>
async function refresh() {
  const [mRes, dRes] = await Promise.all([fetch('/models'), fetch('/drift/check', {method:'POST'})]);
  const models = await mRes.json();
  const drift = await dRes.json();
  document.getElementById('active-model').textContent = models.active_version || 'none';
  document.getElementById('canary-model').textContent = models.canary_version || 'none';
  document.getElementById('canary-ratio').textContent = Math.round((models.canary_ratio || 0) * 100) + '%';
  const ds = document.getElementById('drift-status');
  ds.textContent = (drift.status || 'ok').toUpperCase() + ' (' + (drift.max_psi ?? 0).toFixed(3) + ')';
  ds.style.color = drift.status === 'critical' ? '#ef4444' : (drift.status === 'warning' ? '#f59e0b' : '#22c55e');

  const mb = document.getElementById('models-body');
  mb.innerHTML = Object.values(models.models || {}).reverse().map(m => `
    <tr>
      <td><strong>${m.version}</strong></td>
      <td><span class="pill pill-${m.stage}">${m.stage}</span></td>
      <td>${m.metrics.accuracy}</td>
      <td>${m.metrics.f1_score}</td>
      <td>${m.metrics.roc_auc}</td>
      <td class="muted">${(m.registered_at || '').slice(0,19).replace('T',' ')}Z</td>
    </tr>`).join('');

  const db = document.getElementById('drift-body');
  const feats = Object.entries(drift.features || {});
  db.innerHTML = feats.length ? feats.map(([name, f]) => {
    const pct = Math.min(100, Math.round((f.psi / 0.4) * 100));
    const color = f.severity === 'critical' ? '#ef4444' : (f.severity === 'warning' ? '#f59e0b' : '#22c55e');
    return `<tr>
      <td>${name}</td><td>${f.psi.toFixed(4)}</td><td>${f.ks_statistic.toFixed(4)}</td>
      <td>${f.baseline_mean}</td><td>${f.current_mean}</td>
      <td><div class="bar-bg"><div class="bar-fill" style="width:${pct}%;background:${color};"></div></div></td>
    </tr>`;
  }).join('') : '<tr><td colspan="6" class="muted">No prediction traffic recorded yet.</td></tr>';
  document.getElementById('drift-rec').textContent = drift.recommendation || '';
}
refresh();
setInterval(refresh, 5000);
</script>
</body>
</html>
"""


class SentinelState:
    """Thread-safe runtime state for inference routing, metrics, and drift buffering."""

    def __init__(self, registry: ModelRegistry, buffer_size: int = 500) -> None:
        self.registry = registry
        self._lock = threading.Lock()
        self.start_time = time.monotonic()
        self.recent_observations: collections.deque[dict[str, float]] = collections.deque(maxlen=buffer_size)
        self.requests_total: dict[tuple[str, str, int], int] = {}
        self.predictions_total: dict[tuple[str, str], int] = {}
        self.latency_sum: float = 0.0
        self.latency_count: int = 0
        self.last_drift_report: dict[str, Any] = {
            "status": "no_data",
            "samples_analyzed": 0,
            "max_psi": 0.0,
            "drifted_features": [],
            "features": {},
            "recommendation": "Send prediction traffic before running drift detection.",
        }

    def select_model_version(self, stage_override: str | None = None) -> tuple[str, str]:
        manifest = self.registry.get_manifest()
        active = manifest.get("active_version")
        canary = manifest.get("canary_version")
        canary_ratio = float(manifest.get("canary_ratio") or 0.0)

        if not active:
            raise RuntimeError("No active model is registered")

        if stage_override == "canary" and canary:
            return canary, "canary"
        if stage_override == "active":
            return active, "active"
        if canary and random.random() < canary_ratio:
            return canary, "canary"
        return active, "active"

    def record_request(self, method: str, path: str, status: int, duration: float) -> None:
        with self._lock:
            key = (method, path, status)
            self.requests_total[key] = self.requests_total.get(key, 0) + 1
            self.latency_sum += duration
            self.latency_count += 1

    def record_prediction(self, model_version: str, label: str, features: dict[str, float]) -> None:
        with self._lock:
            key = (model_version, label)
            self.predictions_total[key] = self.predictions_total.get(key, 0) + 1
            clean = {f: float(features[f]) for f in FEATURE_NAMES if f in features}
            self.recent_observations.append(clean)

    def run_drift_check(self) -> dict[str, Any]:
        manifest = self.registry.get_manifest()
        active = manifest.get("active_version")
        if not active:
            return {"status": "error", "error": "No active model registered"}
        artifact = self.registry.load_artifact(active)
        with self._lock:
            obs = list(self.recent_observations)
        report = analyze_drift(artifact["baseline_stats"], obs)
        with self._lock:
            self.last_drift_report = report
        return report

    def render_metrics(self) -> str:
        manifest = self.registry.get_manifest()
        active = manifest.get("active_version")
        canary_ratio = float(manifest.get("canary_ratio") or 0.0)
        with self._lock:
            lines = [
                "# HELP mlops_uptime_seconds Application uptime in seconds.",
                "# TYPE mlops_uptime_seconds gauge",
                f"mlops_uptime_seconds {time.monotonic() - self.start_time:.3f}",
                "# HELP mlops_ready Model readiness state (1 = ready, 0 = not ready).",
                "# TYPE mlops_ready gauge",
                f"mlops_ready {1 if active else 0}",
                "# HELP mlops_canary_traffic_ratio Fraction of traffic routed to canary model.",
                "# TYPE mlops_canary_traffic_ratio gauge",
                f"mlops_canary_traffic_ratio {canary_ratio:.4f}",
                "# HELP mlops_inference_latency_seconds_sum Sum of HTTP latency in seconds.",
                "# TYPE mlops_inference_latency_seconds_sum counter",
                f"mlops_inference_latency_seconds_sum {self.latency_sum:.6f}",
                "# HELP mlops_inference_latency_seconds_count Count of timed HTTP requests.",
                "# TYPE mlops_inference_latency_seconds_count counter",
                f"mlops_inference_latency_seconds_count {self.latency_count}",
                "# HELP mlops_http_requests_total Total HTTP requests handled.",
                "# TYPE mlops_http_requests_total counter",
            ]
            for (method, path, status), count in sorted(self.requests_total.items()):
                lines.append(
                    f'mlops_http_requests_total{{method="{method}",path="{path}",status="{status}"}} {count}'
                )
            lines.append("# HELP mlops_model_predictions_total Total model predictions by version and outcome.")
            lines.append("# TYPE mlops_model_predictions_total counter")
            for (ver, label), count in sorted(self.predictions_total.items()):
                lines.append(
                    f'mlops_model_predictions_total{{model_version="{ver}",outcome="{label}"}} {count}'
                )
            lines.append("# HELP mlops_data_drift_psi Latest PSI score per feature.")
            lines.append("# TYPE mlops_data_drift_psi gauge")
            for feat, info in sorted(self.last_drift_report.get("features", {}).items()):
                lines.append(f'mlops_data_drift_psi{{feature="{feat}"}} {info["psi"]:.4f}')
            return "\n".join(lines) + "\n"


def make_handler(state: SentinelState) -> type[BaseHTTPRequestHandler]:
    class SentinelHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict[str, Any], req_id: str | None = None) -> int:
            body = json.dumps(payload, indent=2).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if req_id:
                self.send_header("X-Request-ID", req_id)
            self.end_headers()
            self.wfile.write(body)
            return status

        def _send_text(self, status: int, text: str, content_type: str) -> int:
            body = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return status

        def _read_json(self) -> dict[str, Any] | None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                return data if isinstance(data, dict) else None
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None

        def do_GET(self) -> None:  # noqa: N802
            started = time.monotonic()
            path = urlparse(self.path).path
            req_id = self.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
            status = HTTPStatus.NOT_FOUND

            try:
                if path == "/":
                    manifest = state.registry.get_manifest()
                    status = self._send_json(
                        HTTPStatus.OK,
                        {
                            "service": APP_NAME,
                            "version": __version__,
                            "environment": ENVIRONMENT,
                            "active_model": manifest.get("active_version"),
                            "canary_model": manifest.get("canary_version"),
                            "endpoints": [
                                "/dashboard",
                                "/health",
                                "/ready",
                                "/metrics",
                                "/models",
                                "/models/promote",
                                "/models/rollback",
                                "/predict",
                                "/drift/check",
                            ],
                        },
                        req_id=req_id,
                    )
                elif path == "/dashboard":
                    status = self._send_text(HTTPStatus.OK, DASHBOARD_HTML, "text/html; charset=utf-8")
                elif path == "/health":
                    status = self._send_json(HTTPStatus.OK, {"status": "ok"}, req_id=req_id)
                elif path == "/ready":
                    active = state.registry.get_manifest().get("active_version")
                    code = HTTPStatus.OK if active else HTTPStatus.SERVICE_UNAVAILABLE
                    status = self._send_json(
                        code,
                        {"status": "ready" if active else "no_active_model", "active_model": active},
                        req_id=req_id,
                    )
                elif path == "/metrics":
                    status = self._send_text(
                        HTTPStatus.OK,
                        state.render_metrics(),
                        "text/plain; version=0.0.4; charset=utf-8",
                    )
                elif path == "/models":
                    status = self._send_json(HTTPStatus.OK, state.registry.get_manifest(), req_id=req_id)
                else:
                    status = self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found", "path": path}, req_id=req_id)
            finally:
                state.record_request("GET", path, int(status), time.monotonic() - started)

        def do_POST(self) -> None:  # noqa: N802
            started = time.monotonic()
            path = urlparse(self.path).path
            req_id = self.headers.get("X-Request-ID", str(uuid.uuid4())[:8])
            status = HTTPStatus.NOT_FOUND

            try:
                if path == "/predict":
                    payload = self._read_json()
                    if payload is None:
                        status = self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON"}, req_id=req_id)
                        return
                    features = payload.get("features", payload)
                    stage_override = self.headers.get("X-Model-Stage")
                    try:
                        model_ver, stage = state.select_model_version(stage_override=stage_override)
                        artifact = state.registry.load_artifact(model_ver)
                        result = predict_one(artifact, features)
                    except (ValueError, KeyError) as exc:
                        status = self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, req_id=req_id)
                        return
                    except RuntimeError as exc:
                        status = self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)}, req_id=req_id)
                        return
                    state.record_prediction(model_ver, result["label"], features)
                    status = self._send_json(
                        HTTPStatus.OK,
                        {
                            "request_id": req_id,
                            "model_version": model_ver,
                            "stage": stage,
                            **result,
                        },
                        req_id=req_id,
                    )
                elif path == "/drift/check":
                    report = state.run_drift_check()
                    status = self._send_json(HTTPStatus.OK, report, req_id=req_id)
                elif path == "/models/promote":
                    payload = self._read_json()
                    if not payload or "version" not in payload:
                        status = self._send_json(
                            HTTPStatus.BAD_REQUEST,
                            {"error": "Field 'version' is required"},
                            req_id=req_id,
                        )
                        return
                    try:
                        updated = state.registry.promote(
                            version=str(payload["version"]),
                            stage=str(payload.get("stage", "active")),
                            canary_ratio=float(payload.get("canary_ratio", 0.2)),
                        )
                    except (KeyError, ValueError) as exc:
                        status = self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)}, req_id=req_id)
                        return
                    status = self._send_json(HTTPStatus.OK, updated, req_id=req_id)
                elif path == "/models/rollback":
                    try:
                        updated = state.registry.rollback()
                    except RuntimeError as exc:
                        status = self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)}, req_id=req_id)
                        return
                    status = self._send_json(HTTPStatus.OK, updated, req_id=req_id)
                else:
                    status = self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found", "path": path}, req_id=req_id)
            finally:
                state.record_request("POST", path, int(status), time.monotonic() - started)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            if os.getenv("QUIET_LOGS", "0") == "1":
                return
            print(
                json.dumps(
                    {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "level": "INFO",
                        "service": APP_NAME,
                        "message": format % args,
                    }
                ),
                flush=True,
            )

    return SentinelHandler


def create_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    registry_dir: str = "registry",
) -> tuple[ThreadingHTTPServer, SentinelState]:
    registry = ModelRegistry(registry_dir)
    state = SentinelState(registry=registry)
    return ThreadingHTTPServer((host, port), make_handler(state)), state


def main() -> None:
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8080"))
    registry_dir = os.getenv("REGISTRY_DIR", "registry")
    server, _ = create_server(host=host, port=port, registry_dir=registry_dir)
    print(
        json.dumps(
            {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "level": "INFO",
                "service": APP_NAME,
                "message": f"Listening on http://{host}:{port} (registry={registry_dir}, env={ENVIRONMENT})",
            }
        ),
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
