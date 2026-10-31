# Technical Report: Fraud Alert Triage Agents on AWS

**Repository:** `LitHaxor/bedrock-fraud-agent`  
**Date:** 2026-10-31  
**Author:** LitHaxor  
**Stack:** Python 3.12, Strands Agents (`1.71.0`), Amazon Bedrock, Bedrock AgentCore (`1.30.0`), MCP (`2.3.0`, stdio), OpenTelemetry, MLflow (`3.19.0`), Docker

---

## 1. Executive Summary

`bedrock-fraud-agent` is a two-agent fraud alert triage service built for AWS Bedrock and Bedrock AgentCore Runtime. When a card transaction is held as a fraud alert, an **investigator** agent collects structured facts and bank policy sections through local Model Context Protocol (MCP) tools and drafts a case (`block`, `verify`, or `clear`). A **reviewer** agent independently queries the same MCP tools to audit the draft and can send the case back once if any quoted number or policy conclusion does not match the underlying records. A human analyst makes the final decision.

All non-Bedrock components (synthetic dataset preparation, MCP stdio server, unit and integration tests, drift monitoring logged to MLflow, Docker container build, health check, and GitHub Actions CI) were verified end to end. Live Bedrock evaluation runs (`make eval`) remain gated on configuring an AWS profile with Bedrock model access.

---

## 2. System Architecture

The control flow is orchestrated in plain Python (`fraud_agent/agents.py`) rather than an open-ended autonomous loop, keeping execution order deterministic and straightforward to audit.

```
Held Alert (txn_id)
      |
      v
[ Investigator Agent ]  <--- 1 retry if rejected ---  [ Reviewer Agent ]
      |                                                      |
      +------------------ MCP over stdio --------------------+
      |   get_alert(txn_id) · card_history(txn_id, days)     |
      |   search_guidelines(query)                           |
      v                                                      v
         Structured Case Output (Case + Review Pydantic models)
         -> decision, reasons[], note, approved, problems[],
            rounds, input_tokens, output_tokens
```

### Core Components

| Component | Module | Responsibility |
|---|---|---|
| Agent orchestration | `fraud_agent/agents.py` | Configures two `Strands` agents backed by `BedrockModel` (default `global.anthropic.claude-opus-5-6` in `eu-central-1`), bounded to `ROUNDS = 2`. Enforces Pydantic schemas (`Case`, `Review`) and tracks accumulated token usage plus a SHA-256 `prompts_version()`. |
| MCP tool server | `fraud_agent/mcp_server.py` | Exposes three read-only tools (`get_alert`, `card_history`, `search_guidelines`) over stdio via `MCPServer("fraud-tools")`. Never exposes the ground-truth `is_fraud` label. |
| Data access layer | `fraud_agent/data.py` | Loads cached Parquet tables (`alerts.parquet`, `history.parquet`) and computes transaction ratios (`amount_ratio_30d`, `category_fraud_rate_pct`, 1h/24h velocity, minutes since previous transaction) and 90-day card history summaries. |
| Policy search | `fraud_agent/guidelines.py` | Indexes markdown sections across 6 bank policy documents in `guidelines/` and ranks top matching sections by keyword frequency. |
| Runtime entrypoint | `fraud_agent/app.py` | Wraps `triage_alert()` inside `BedrockAgentCoreApp` (`@app.entrypoint`) on port `8080`, initializing OpenTelemetry export when `OTEL_EXPORTER_OTLP_ENDPOINT` is set. |
| Evaluation suite | `fraud_agent/evals.py` | Runs 20 holdout alerts (10 fraud, 10 legitimate, fixed seed), performs deterministic number-grounding checks, runs an LLM judge (`global.anthropic.claude-sonnet-5-6`), exports `to_label.csv` for human review with Cohen's kappa, enforces quality gates, and logs runs to MLflow. |
| Drift monitor | `fraud_agent/drift.py` | Computes Population Stability Index (PSI) across amount, transaction hour, and merchant category, classifying `stable` (< 0.1), `watch` (0.1 to 0.25), and `drift` (>= 0.25), logged to MLflow. |

---

## 3. Data and Grounding Design

- **Dataset:** Synthetic Sparkov card transactions generated from `../aws_ml` via `scripts/make_data.py` into `data/alerts.parquet` (500 labeled alerts, SHA-256 prefix `37db1f29`) and `data/history.parquet` (90 days of prior card history per alert, SHA-256 prefix `2761b1a2`). Personal fields are stripped and card numbers are replaced; data files are excluded from version control via `.gitignore`.
- **Policy corpus:** Six fictional operational policy documents under `guidelines/` (`hold_and_resolution.md`, `high_risk_patterns.md`, `transaction_verification.md`, `false_positives.md`, `kyc_verification.md`, `customer_communication.md`).
- **Hallucination defense:** Both agents are instructed to quote numbers strictly from tool outputs. The evaluation harness (`unsupported_numbers()`) parses every numeric token in the investigator's `reasons` list and verifies that it matches a value present in the alert facts, card history, or guideline text (allowing rounding to the quoted decimal precision).

---

## 4. Evaluation, Quality Gates, and Drift Monitoring

### Evaluation Pipeline (`fraud_agent/evals.py`)

1. **Deterministic checks:** Computes `accuracy`, `recall`, `precision` (treating `block` and `verify` as flagged), reviewer approval rate, send-back rate, median latency (`seconds_p50`), average input/output tokens, and `no_invented_numbers`.
2. **LLM-as-a-Judge:** A separate Bedrock model inspects only the factual tool inputs and the drafted case (never the ground-truth label) and outputs a structured `Judgment(passes, why)`.
3. **Human agreement:** Evaluators fill in `to_label.csv` and save it as `evals/labels.csv`; `make score` calculates human pass rate, raw judge agreement, and Cohen's kappa (`judge_kappa`).
4. **Release gate:** Fails with exit code 1 if `recall < 0.80` or `no_invented_numbers < 0.90`.

### Drift Monitoring (`fraud_agent/drift.py`)

Reference baseline transactions (before June 2020) are compared against December transactions across two scenarios:

| Scenario | PSI Amount | PSI Hour | PSI Category | Classification |
|---|---:|---:|---:|---|
| December baseline vs. March to May | `0.000` | `0.000` | `0.001` | Stable |
| December with amounts injected in cents (100x) | `7.698` | `0.000` | `0.001` | Drift (`amount`) |

![MLflow PSI drift comparison across baseline and injected amount shift](docs/img/mlflow-drift.png)

---

## 5. Verification Results

All checks below were executed locally and are mirrored in `.github/workflows/ci.yml` (two jobs: `test` and `image`, requiring no AWS credentials):

| Verification Check | Command | Recorded Outcome |
|---|---|---|
| Lint and formatting | `make lint` | Clean (`ruff` check and format) |
| Automated test suite | `make test` | 26 passed, 83.4% line coverage (CI gate: 80%) |
| Drift analysis + MLflow logging | `make drift` | Baseline stable (`0.000 / 0.000 / 0.001`); injected cents shift flagged (`7.698`) |
| Container image and health check | `make smoke-image` | 796 MB arm64 image built; `/ping` returns `Healthy` without AWS credentials |
| Containerized MCP tool loading | `docker run` + `tools_client()` | All 3 MCP tools listed over stdio against mounted `data/`; `get_alert` returned alert payload |
| Live Bedrock agent evaluations | `make eval` | Pending personal AWS profile with Bedrock model access enabled |

---

## 6. Known Limitations and Next Steps

1. **Bedrock evaluation run pending:** Recall, precision, invented-number rate, judge pass rate, and human-judge Cohen's kappa have not yet been populated from live Bedrock inference.
2. **Eval sample size:** 20 holdout alerts provide fast smoke feedback but wide confidence intervals; expanding the holdout set will improve statistical power.
3. **Number check scope:** `unsupported_numbers()` catches fabricated values but does not catch real tool values applied to the wrong metric; the reviewer agent, LLM judge, and human labels cover semantic accuracy.
4. **Synthetic seasonality:** The Sparkov dataset has no organic seasonal drift, so drift detection is currently verified via an injected unit-conversion shift (dollars to cents).
5. **AgentCore deployment:** Deployment steps using `@aws/agentcore` (`agentcore create`, `agentcore add runtime`, `agentcore deploy`) remain to be executed and documented against an AWS account.
