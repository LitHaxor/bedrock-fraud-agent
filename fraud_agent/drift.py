"""Population stability index (PSI) between the transactions the agents were built on and newer ones."""

import os

import numpy as np
import pandas as pd

from fraud_agent import data

WATCH, ALERT = 0.1, 0.25
FLOOR = 1e-4


def _psi(ref: np.ndarray, cur: np.ndarray) -> float:
    ref, cur = np.clip(ref, FLOOR, None), np.clip(cur, FLOOR, None)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def psi(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.histogram(reference, edges)[0] / len(reference)
    cur = np.histogram(current, edges)[0] / len(current)
    return _psi(ref, cur)


def category_psi(reference: pd.Series, current: pd.Series) -> float:
    ref, cur = reference.value_counts(normalize=True).align(
        current.value_counts(normalize=True), fill_value=0
    )
    return _psi(ref.to_numpy(), cur.to_numpy())


def report(reference: pd.DataFrame, current: pd.DataFrame) -> dict[str, float]:
    return {
        "amount": psi(reference.amount, current.amount),
        "hour": psi(reference.time.dt.hour, current.time.dt.hour),
        "category": category_psi(reference.category, current.category),
    }


def level(value: float) -> str:
    return "drift" if value >= ALERT else "watch" if value >= WATCH else "stable"


def main() -> None:
    h = data.history()
    reference = h[h.time < "2020-06-01"]
    december = h[h.time >= "2020-12-01"]
    scenarios = {
        "december": december,
        "december_amounts_in_cents": december.assign(amount=december.amount * 100),
    }
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
    import mlflow

    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{data.ROOT / 'mlflow.db'}"))
    mlflow.set_experiment("fraud-agent-drift")
    for name, current in scenarios.items():
        values = report(reference, current)
        print(name, {k: f"{v:.3f} {level(v)}" for k, v in values.items()})
        with mlflow.start_run(run_name=name):
            mlflow.log_metrics({f"psi_{k}": v for k, v in values.items()})


if __name__ == "__main__":
    main()
