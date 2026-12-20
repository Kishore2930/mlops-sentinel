.PHONY: train train-canary test lint run smoke drift-sim docker-up docker-down k8s-apply

train:
	python3 scripts/retrain_pipeline.py --registry-dir registry --data-path data/churn_train.csv --version v1.0.0 --promote-to active

train-canary:
	python3 scripts/retrain_pipeline.py --registry-dir registry --data-path data/churn_v2.csv --seed 202 --version v2.0.0 --promote-to canary

test:
	QUIET_LOGS=1 python3 -m unittest discover -s tests -v

lint:
	python3 -m compileall -q mlops_sentinel scripts tests

run:
	python3 -m mlops_sentinel.server

smoke:
	python3 scripts/smoke_test.py --url http://127.0.0.1:8080

drift-sim:
	python3 scripts/simulate_drift.py --url http://127.0.0.1:8080 --samples 150 --drift-strength 1.3

docker-up:
	docker compose up --build -d

docker-down:
	docker compose down

k8s-apply:
	kubectl apply -f k8s/deployment.yaml
