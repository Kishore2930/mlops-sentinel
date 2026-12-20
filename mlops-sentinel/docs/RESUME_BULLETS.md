# Resume Bullet Points — MLOps Sentinel

Tailored for a **B.Tech AI & Data Science** graduate applying to **DevOps, MLOps, ML Engineer, or Platform Engineering** roles. Pick the 2–3 bullets that best match the job description.

## Project Entry Header
**MLOps Sentinel — End-to-End Automated MLOps Platform** | *Python, Docker, Kubernetes, Prometheus, Grafana, Terraform, GitHub Actions*

## Bullet Options (Copy & Paste)
- Designed and built an end-to-end MLOps platform with zero external runtime dependencies covering reproducible ML training, SHA-256-verified model registry versioning, canary traffic routing, and one-command rollback.
- Implemented real-time covariate drift monitoring using Population Stability Index (PSI) and the two-sample Kolmogorov-Smirnov (KS) statistic, exposing live feature drift gauges and Prometheus alerting rules (`PSI >= 0.25`).
- Built a multi-threaded inference API and live observability dashboard with structured JSON logs, Kubernetes liveness/readiness probes, and automated smoke-test verification.
- Authored a CI/CD and scheduled Continuous Training (CT) pipeline in GitHub Actions enforcing model quality gates (`F1 >= 0.72`, `ROC-AUC >= 0.78`), multi-stage non-root Docker builds, and Trivy vulnerability scanning.
- Provisioned cloud-native deployment manifests including Kubernetes `Deployment`/`Service`/`HorizontalPodAutoscaler`, Docker Compose (Prometheus + Grafana), and AWS Terraform IaC (versioned, encrypted S3 model registry + CloudWatch).

## Interview Talking Points to Prepare
1. **Why PSI + KS together?** PSI measures binned distribution shift in a single score ideal for alerting thresholds (`0.10` warning / `0.25` critical); KS measures the max vertical CDF gap without relying on bin boundaries.
2. **How do you prevent train-serve skew?** Feature scaling parameters (`mean`, `std`) and feature order are persisted inside the versioned model artifact alongside the weights and verified via SHA-256 on load.
3. **Why canary rollouts instead of immediate cutover?** Routing a controlled fraction (e.g., 20%) to a challenger model lets you compare live prediction distributions and latency while keeping instant rollback available if metrics degrade.
