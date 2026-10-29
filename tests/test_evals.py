import json
import math

from fraud_agent import data, evals


def row(txn_id, decision, is_fraud, judge_passes=True, unsupported=(), approved=True):
    return {
        "txn_id": txn_id,
        "decision": decision,
        "is_fraud": is_fraud,
        "approved": approved,
        "rounds": 1,
        "unsupported_numbers": list(unsupported),
        "judge_passes": judge_passes,
        "seconds": 10.0,
        "input_tokens": 1000,
        "output_tokens": 100,
    }


def test_pick_cases_is_balanced_holdout_and_repeatable(tiny_data):
    picks = evals.pick_cases(data.alerts(), n=2)
    assert picks == evals.pick_cases(data.alerts(), n=2)
    assert sorted(data.alerts().loc[picks, "is_fraud"]) == [0, 1]
    assert "t5" not in picks


def test_numbers_copied_or_rounded_from_the_sources_pass():
    sources = '{"amount": 1128.26, "amount_vs_30d_mean": 14.5, "transactions_last_24h": 3}'
    assert (
        evals.unsupported_numbers(["$1,128.26 is 14.5x the mean", "about 14 times", "3 in 24 hours"], sources)
        == []
    )


def test_invented_numbers_are_flagged():
    assert evals.unsupported_numbers(["12 transactions in the last hour"], '{"transactions_last_1h": 1}') == [
        "12"
    ]


def test_kappa():
    assert evals.kappa([1, 1, 0, 0], [1, 0, 0, 0]) == 0.5
    assert math.isnan(evals.kappa([1, 1], [1, 1]))


def test_summarize_scores_decisions_and_agreement():
    rows = [
        row("a", "block", 1),
        row("b", "verify", 0, judge_passes=False),
        row("c", "clear", 1, unsupported=["12"]),
        row("d", "clear", 0),
    ]
    metrics = evals.summarize(rows, labels={"a": 1, "b": 1, "c": 0, "d": 1})
    assert metrics["accuracy"] == 0.5 and metrics["recall"] == 0.5 and metrics["precision"] == 0.5
    assert metrics["no_invented_numbers"] == 0.75 and metrics["judge_pass_rate"] == 0.75
    assert metrics["human_labels"] == 4 and metrics["judge_agreement"] == 0.5
    assert evals.gate(metrics) == ["recall 0.50 < 0.8", "no_invented_numbers 0.75 < 0.9"]


def test_summarize_without_labels_has_no_agreement():
    assert "judge_kappa" not in evals.summarize([row("a", "block", 1)], labels={})


def test_read_labels_skips_blank_rows(tmp_path):
    path = tmp_path / "labels.csv"
    path.write_text("txn_id,decision,reasons,note,passes\na,block,r,n,1\nb,clear,r,n,\nc,clear,r,n,0\n")
    assert evals.read_labels(path) == {"a": 1, "c": 0}


def test_score_logs_to_mlflow_and_exits_by_the_gate(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(evals, "read_labels", lambda: {})
    for name, decision in (("caught", "block"), ("missed", "clear")):
        (tmp_path / name).mkdir()
        cases = [{**row(t, decision, 1), "reasons": [], "note": ""} for t in ("a", "b")]
        (tmp_path / name / "cases.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cases))
    assert evals.main(["score", str(tmp_path / "caught")]) == 0
    assert evals.main(["score", str(tmp_path / "missed")]) == 1
    assert evals.main([]) == 2
    runs = mlflow.search_runs(experiment_names=["fraud-agent-evals"])
    assert sorted(runs["metrics.recall"]) == [0.0, 1.0]
