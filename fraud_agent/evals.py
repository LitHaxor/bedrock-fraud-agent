"""Runs the agents on held-out alerts and scores them by code checks, an LLM judge and your own labels."""

import csv
import json
import math
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from statistics import mean, median

import pandas as pd
from pydantic import BaseModel, Field
from strands import Agent
from strands.models import BedrockModel

from fraud_agent import data, guidelines
from fraud_agent.agents import (
    MODEL_ID,
    REGION,
    make_agents,
    prompts_version,
    setup_tracing,
    tools_client,
    triage,
)

CASES = 20
JUDGE_MODEL_ID = os.environ.get("JUDGE_MODEL_ID", "global.anthropic.claude-sonnet-5-6")
RUNS = data.ROOT / "evals" / "runs"
LABELS = data.ROOT / "evals" / "labels.csv"
GATE = {"recall": 0.8, "no_invented_numbers": 0.9}
NUMBER = re.compile(r"\d+(?:\.\d+)?")

JUDGE = """\
You check a fraud case note against the facts it was written from.
Pass it only if every reason is true of the facts and the decision follows from them. \
Fail it if a reason misstates a fact, calls a normal value unusual, or ignores a strong signal."""


class Judgment(BaseModel):
    passes: bool
    why: str = Field(description="One sentence")


def pick_cases(alerts: pd.DataFrame, n: int = CASES, seed: int = 0) -> list[str]:
    """Half fraud, half legitimate, from the holdout cards only."""
    holdout = alerts[alerts.split == "holdout"]
    picks = [holdout[holdout.is_fraud == label].sample(n // 2, random_state=seed) for label in (1, 0)]
    return list(pd.concat(picks).index)


def unsupported_numbers(reasons: list[str], sources: str) -> list[str]:
    """Numbers in the reasons that match no number in the sources, allowing for rounding."""
    known = [float(x) for x in NUMBER.findall(sources.replace(",", ""))]

    def supported(x: str) -> bool:
        decimals = len(x.partition(".")[2])
        return any(round(k, decimals) == float(x) for k in known)

    return [x for r in reasons for x in NUMBER.findall(r.replace(",", "")) if not supported(x)]


def kappa(a: list[int], b: list[int]) -> float:
    """Cohen's kappa for two lists of 0/1 labels; nan when both raters only ever give one label."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    expected = pa * pb + (1 - pa) * (1 - pb)
    return math.nan if expected == 1 else (observed - expected) / (1 - expected)


def summarize(rows: list[dict], labels: dict[str, int]) -> dict[str, float]:
    flagged = [r["decision"] != "clear" for r in rows]
    fraud = [r["is_fraud"] == 1 for r in rows]
    caught = sum(f and y for f, y in zip(flagged, fraud))
    metrics = {
        "cases": len(rows),
        "accuracy": mean(f == y for f, y in zip(flagged, fraud)),
        "recall": caught / max(1, sum(fraud)),
        "precision": caught / max(1, sum(flagged)),
        "approved_by_reviewer": mean(r["approved"] for r in rows),
        "sent_back": mean(r["rounds"] > 1 for r in rows),
        "no_invented_numbers": mean(not r["unsupported_numbers"] for r in rows),
        "judge_pass_rate": mean(r["judge_passes"] for r in rows),
        "seconds_p50": median(r["seconds"] for r in rows),
        "input_tokens_per_case": mean(r["input_tokens"] for r in rows),
        "output_tokens_per_case": mean(r["output_tokens"] for r in rows),
    }
    labelled = [r for r in rows if r["txn_id"] in labels]
    if labelled:
        human = [labels[r["txn_id"]] for r in labelled]
        judge = [int(r["judge_passes"]) for r in labelled]
        metrics["human_labels"] = len(labelled)
        metrics["human_pass_rate"] = mean(human)
        metrics["judge_agreement"] = mean(h == j for h, j in zip(human, judge))
        metrics["judge_kappa"] = kappa(human, judge)
    return metrics


def gate(metrics: dict[str, float]) -> list[str]:
    return [f"{k} {metrics[k]:.2f} < {floor}" for k, floor in GATE.items() if metrics[k] < floor]


def read_labels(path: Path = LABELS) -> dict[str, int]:
    if not path.exists():
        return {}
    with path.open() as f:
        return {row["txn_id"]: int(row["passes"]) for row in csv.DictReader(f) if row["passes"].strip()}


def make_judge(model_id: str = JUDGE_MODEL_ID):
    model = BedrockModel(model_id=model_id, region_name=REGION)

    def judge(case: dict, facts: dict) -> Judgment:
        agent = Agent(model=model, system_prompt=JUDGE, callback_handler=None)
        shown = {k: case[k] for k in ("decision", "reasons", "note")}
        prompt = f"Facts:\n{json.dumps(facts)}\n\nCase:\n{json.dumps(shown)}"
        return agent(prompt, structured_output_model=Judgment).structured_output

    return judge


def log(run_dir: Path, metrics: dict[str, float], name: str) -> None:
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{data.ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("fraud-agent-evals")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(
            {
                "model_id": MODEL_ID,
                "judge_model_id": JUDGE_MODEL_ID,
                "prompts": prompts_version(),
                "run": run_dir.name,
            }
        )
        mlflow.log_metrics({k: v for k, v in metrics.items() if not math.isnan(v)})
        mlflow.log_artifact(str(run_dir / "cases.jsonl"))


def run(n: int = CASES) -> tuple[Path, dict[str, float]]:
    setup_tracing()
    judge = make_judge()
    rows = []
    with tools_client() as client:
        tools = client.list_tools_sync()
        for txn_id in pick_cases(data.alerts(), n):
            start = time.perf_counter()
            case = triage(txn_id, *make_agents(tools))
            seconds = time.perf_counter() - start
            facts = {"alert": data.alert_facts(txn_id), "history": data.card_summary(txn_id)}
            verdict = judge(case, facts)
            rows.append(
                {
                    **case,
                    "is_fraud": int(data.alerts().loc[txn_id, "is_fraud"]),
                    "seconds": round(seconds, 1),
                    "unsupported_numbers": unsupported_numbers(
                        case["reasons"], json.dumps(facts) + guidelines.all_text()
                    ),
                    "judge_passes": verdict.passes,
                    "judge_why": verdict.why,
                }
            )
            print(
                f"{txn_id[:8]} {case['decision']:<6} approved={case['approved']} {seconds:.0f}s", flush=True
            )
    run_dir = RUNS / datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True)
    (run_dir / "cases.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    with (run_dir / "to_label.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["txn_id", "decision", "reasons", "note", "passes"])
        for r in rows:
            writer.writerow([r["txn_id"], r["decision"], " | ".join(r["reasons"]), r["note"], ""])
    metrics = summarize(rows, read_labels())
    log(run_dir, metrics, "run")
    return run_dir, metrics


def score(run_dir: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in (run_dir / "cases.jsonl").read_text().splitlines()]
    metrics = summarize(rows, read_labels())
    log(run_dir, metrics, "score")
    return metrics


def main(argv: list[str]) -> int:
    if argv[:1] == ["score"] and len(argv) == 2:
        metrics = score(Path(argv[1]))
    elif argv == ["run"]:
        run_dir, metrics = run()
        print(f"Cases in {run_dir}. Label to_label.csv, save it as {LABELS}, then: make score RUN={run_dir}")
    else:
        print("usage: python -m fraud_agent.evals run | score RUN_DIR")
        return 2
    print(json.dumps(metrics, indent=2))
    failures = gate(metrics)
    for failure in failures:
        print("GATE FAILED:", failure)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
