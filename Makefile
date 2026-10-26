PY := .venv/bin/python
RUFF := .venv/bin/ruff
IMAGE := fraud-agent:dev

.PHONY: venv data test lint format eval score drift mlflow serve triage traces image smoke-image

venv:
	uv venv --allow-existing -p 3.12 .venv
	uv pip install -p $(PY) -e '.[dev]'

data:
	$(PY) scripts/make_data.py

test:
	$(PY) -m pytest -q --cov=fraud_agent --cov-report=term-missing --cov-fail-under=80

lint:
	$(RUFF) format --check .
	$(RUFF) check .

format:
	$(RUFF) format .
	$(RUFF) check --fix .

eval:
	@test -n "$(AWS_PROFILE)" || (echo "Set AWS_PROFILE to your personal AWS profile first." && exit 1)
	$(PY) -m fraud_agent.evals run

score:
	$(PY) -m fraud_agent.evals score $(RUN)

drift:
	$(PY) -m fraud_agent.drift

mlflow:
	.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5001   # macOS holds 5000

serve:
	@test -n "$(AWS_PROFILE)" || (echo "Set AWS_PROFILE to your personal AWS profile first." && exit 1)
	$(PY) -m fraud_agent.app

triage:
	curl -s localhost:8080/invocations -H 'Content-Type: application/json' -d '{"txn_id": "$(TXN)"}'

traces:
	docker run --rm -p 16686:16686 -p 4318:4318 jaegertracing/jaeger:latest

image:
	docker build -t $(IMAGE) .

# Starts the container without AWS credentials and checks the AgentCore health route.
smoke-image: image
	-@docker rm -f fraud-agent-smoke >/dev/null 2>&1
	docker run -d --name fraud-agent-smoke -p 127.0.0.1:8081:8080 $(IMAGE) >/dev/null
	@ok=1; for i in $$(seq 1 30); do if curl -sf localhost:8081/ping; then ok=0; echo; break; fi; sleep 1; done; \
		docker rm -f fraud-agent-smoke >/dev/null; exit $$ok
