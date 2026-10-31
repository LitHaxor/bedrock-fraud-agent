# Fraud alert triage agents on AWS

> **Technical Report:** [report.md](report.md) | [report.pdf](report.pdf)

Two Strands agents triage held card transactions for a fraud analyst. The investigator looks up the facts through MCP tools and proposes block, verify or clear. The reviewer checks the case and sends it back once if a reason is wrong. A person makes the final call.

```
alert ─▶ investigator ─▶ reviewer ─▶ case for the analyst: decision, reasons, note, approved
              ▲  sent back once  │
              └──────────────────┘
   both agents use MCP tools over stdio: get_alert · card_history · search_guidelines
   model on Bedrock · entrypoint for AgentCore Runtime · OTel traces · evals and drift in MLflow
```

| Piece | Where |
|---|---|
| Strands, two agents | `fraud_agent/agents.py`. The order is plain Python, so it is fixed and easy to audit. |
| Bedrock | `BedrockModel`; `MODEL_ID` defaults to `global.anthropic.claude-opus-5-6` |
| MCP | `fraud_agent/mcp_server.py`: three tools the agents reach over stdio |
| AgentCore Runtime | `fraud_agent/app.py`: the `BedrockAgentCoreApp` entrypoint |
| OpenTelemetry | Strands spans, exported when `OTEL_EXPORTER_OTLP_ENDPOINT` is set |
| Evals: code, LLM and human | `fraud_agent/evals.py`: decisions against labels and an invented-number check; an LLM judge; your own labels, with agreement and Cohen's kappa; a gate that fails the run |
| MLflow | every eval and drift run is logged to `mlflow.db` |
| Drift | `fraud_agent/drift.py`: PSI on amount, hour and category |
| Docker | `Dockerfile`: the AgentCore entrypoint on port 8080, data mounted at `/app/data` |
| GitHub Actions | `.github/workflows/ci.yml`: lint, tests with an 80% coverage gate, image build and health check, no AWS needed |

## Run

```bash
make venv data test        # no AWS needed
make drift                 # no AWS needed
make mlflow                # MLflow on http://localhost:5001: drift and eval runs
make smoke-image           # builds the container and checks /ping, no AWS needed

export AWS_PROFILE=<your personal profile> AWS_REGION=eu-central-1   # enable the model in Bedrock first
make eval                  # 20 held-out alerts; prints metrics, fails below the gate
make score RUN=evals/runs/<run>   # after you fill in to_label.csv and save it as evals/labels.csv

make traces                # Jaeger on http://localhost:16686, in another terminal
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4318 make serve
make triage TXN=<txn_id>
```

Deploying to AgentCore Runtime uses the AgentCore CLI (`npm install -g @aws/agentcore`, then `agentcore create`, `agentcore add runtime`, `agentcore deploy`). Not done yet; the exact steps go here once they have worked. AgentCore Runtime runs arm64 containers, which is what `make image` builds on Apple silicon.

## Data

Synthetic Sparkov card transactions, copied from `../aws_ml` by `make data` and never committed. Personal fields are dropped and card numbers replaced. The guidelines are fictional.

## Results

Numbers go in [docs/results.md](docs/results.md) first, with the command that produced them.

| Check | Result |
|---|---|
| Drift, December against March to May (PSI amount / hour / category) | 0.000 / 0.000 / 0.001, stable |
| Drift, December with amounts in cents | amount 7.698, drift |
| Tests | 26 passed, 83.4% line coverage (gate 80%) |
| Container | `/ping` healthy with no AWS credentials; the MCP tools load on the mounted data |
| Agent evals: recall, precision, invented numbers, judge pass rate, judge and human kappa | not run yet: `make eval` needs a personal AWS profile with Bedrock access |

![MLflow: PSI per drift scenario; only the amounts in cents cross the drift line](docs/img/mlflow-drift.png)

## Known limits

- 20 eval cases is small; treat the rates as rough.
- The invented-number check catches made-up numbers, not real numbers used wrongly. The judge and your labels cover that.
- The synthetic data has no seasonal drift, so only an injected change shows up in the drift report.
