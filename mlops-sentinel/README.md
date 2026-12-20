# MLOps Sentinel — End-to-End Automated MLOps Platform

An end-to-end, zero-dependency **MLOps & AI Infrastructure** project that demonstrates the complete lifecycle of a production machine learning system: reproducible training, quality-gated model registry with SHA-256 integrity checks, real-time canary serving, **PSI / KS data drift detection**, Prometheus alerting, Kubernetes autoscaling, Terraform IaC, and a built-in live control-plane dashboard.

> Built to run out of the box with **only Python 3.11+**—no external pip installs or paid cloud keys required.

## Architecture

```mermaid
flowchart LR
    A["Synthetic Churn Data"] --> B["CT Training Pipeline\n(Quality Gate: F1 & AUC)"]
    B --> C["Versioned Model Registry\n(SHA-256 Checksum)"]
    C --> D["Serving API + Canary Router\n(/predict, /promote, /rollback)"]
    D --> E["Live HTML Dashboard\n(/dashboard)"]
    D --> F["PSI / KS Drift Detector\n(/drift/check)"]
    D --> G["Prometheus & Alerting\n(/metrics + alerts.yml)"]
    G --> H["Grafana"]
```

## Key Capabilities

- **End-to-End ML Pipeline (`mlops_sentinel/model.py`, `scripts/retrain_pipeline.py`)**: Generates reproducible customer churn data, applies standardized scaling (persisted inside the artifact to eliminate train-serve skew), trains an L2-regularized logistic regression classifier, and computes Accuracy, Precision, Recall, F1-Score, and ROC-AUC.
- **Model Registry with Integrity Verification (`mlops_sentinel/registry.py`)**: Stores versioned JSON artifacts with SHA-256 checksum verification, supports `active` / `canary` / `archived` stages, and enables instant one-command rollback.
- **Real-Time Drift Detection (`mlops_sentinel/drift.py`)**: Computes **Population Stability Index (PSI)** and the **two-sample Kolmogorov-Smirnov (KS) statistic** comparing live inference payloads against the training baseline, classifying drift as `ok`, `warning`, or `critical`.
- **Production Serving API & Live Dashboard (`mlops_sentinel/server.py`)**: Multi-threaded HTTP server with correlation IDs, JSON structured logs, canary traffic splitting (`X-Model-Stage` override or ratio), Prometheus exposition metrics, and an interactive dark-mode dashboard at `/dashboard`.
- **Cloud-Native DevOps Stack**: Multi-stage non-root `Dockerfile`, `docker-compose.yml` (App + Prometheus + Grafana), alert rules (`monitoring/alerts.yml`), Kubernetes manifests (`k8s/deployment.yaml` with HPA & probes), AWS Terraform IaC (`terraform/main.tf`), and GitHub Actions CI/CD + scheduled CT (`.github/workflows/mlops-ci-cd.yml`).

## Quick Start (Local)

```bash
# 1. Run unit & integration tests
QUIET_LOGS=1 python3 -m unittest discover -s tests -v

# 2. Train and register baseline model v1.0.0 (with CI quality gate)
python3 scripts/retrain_pipeline.py --registry-dir registry --data-path data/churn_train.csv --version v1.0.0

# 3. Start the serving API and live dashboard
python3 -m mlops_sentinel.server
```

Open `http://127.0.0.1:8080/dashboard` in your browser, then run in a second terminal:

```bash
# Run automated smoke tests
python3 scripts/smoke_test.py --url http://127.0.0.1:8080

# Simulate covariate drift and inspect the PSI/KS report
python3 scripts/simulate_drift.py --url http://127.0.0.1:8080 --samples 150 --drift-strength 1.3
```

## API Reference

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/dashboard` | Live HTML control plane showing active/canary models and PSI drift bars |
| `GET` | `/health` | Kubernetes liveness probe |
| `GET` | `/ready` | Kubernetes readiness probe (`503` when no active model is loaded) |
| `GET` | `/metrics` | Prometheus metrics (latency, request counts, prediction outcomes, PSI) |
| `GET` | `/models` | Inspect manifest and all registered model versions |
| `POST` | `/predict` | Run churn prediction with optional `X-Model-Stage: canary` routing |
| `POST` | `/drift/check` | Execute PSI + KS drift analysis against the active model baseline |
| `POST` | `/models/promote` | Promote a model version to `active` or `canary` with `canary_ratio` |
| `POST` | `/models/rollback` | Instantly roll back to the previous `active` model version |

## Container & Kubernetes Deployment

```bash
# App + Prometheus (9090) + Grafana (3000)
docker compose up --build -d

# Kubernetes Deployment, Service, ConfigMap & HPA
kubectl apply -f k8s/deployment.yaml
```

## Resume Bullets

See [`docs/RESUME_BULLETS.md`](docs/RESUME_BULLETS.md) for copy-pasteable resume bullets tailored for a B.Tech AI & DS graduate.
