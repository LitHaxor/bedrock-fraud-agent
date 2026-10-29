import numpy as np
import pandas as pd

from fraud_agent import drift

rng = np.random.default_rng(0)
AMOUNTS = pd.Series(rng.lognormal(3, 1, 5000))


def test_same_distribution_is_stable():
    value = drift.psi(AMOUNTS[:2500], AMOUNTS[2500:])
    assert value < 0.02 and drift.level(value) == "stable"


def test_amounts_in_cents_are_drift():
    assert drift.level(drift.psi(AMOUNTS, AMOUNTS * 100)) == "drift"


def test_new_category_raises_category_psi():
    reference = pd.Series(["grocery"] * 50 + ["travel"] * 50)
    current = pd.Series(["grocery"] * 40 + ["travel"] * 40 + ["crypto"] * 20)
    assert drift.category_psi(reference, current) > drift.WATCH


def test_levels():
    assert [drift.level(v) for v in (0.05, 0.1, 0.25)] == ["stable", "watch", "drift"]


def test_main_logs_both_scenarios_to_mlflow(tmp_path, monkeypatch):
    import mlflow

    from fraud_agent import data

    n = 3000
    history = pd.DataFrame(
        {
            "time": pd.date_range("2020-01-01", "2020-12-31", periods=n),
            "amount": rng.lognormal(3, 1, n),
            "category": rng.choice(["grocery_pos", "shopping_net", "travel"], n),
        }
    )
    monkeypatch.setattr(data, "history", lambda: history)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.chdir(tmp_path)
    drift.main()
    runs = mlflow.search_runs(experiment_names=["fraud-agent-drift"])
    amount = dict(zip(runs["tags.mlflow.runName"], runs["metrics.psi_amount"]))
    assert amount["december"] < drift.WATCH and amount["december_amounts_in_cents"] > drift.ALERT
