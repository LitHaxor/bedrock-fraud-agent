"""Copies the alerts and card histories this project uses out of ../aws_ml (synthetic Sparkov data)."""

import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AWS_ML = Path(os.environ.get("AWS_ML_DIR", ROOT.parent / "aws_ml"))
ALERT_COLUMNS = [
    "txn_id",
    "time",
    "card_id",
    "merchant",
    "category",
    "amount",
    "category_fraud_rate",
    "amount_mean_30d",
    "amount_ratio_30d",
    "txn_count_1h",
    "txn_count_24h",
    "seconds_since_last",
    "is_fraud",
    "split",
]
HISTORY_COLUMNS = ["txn_id", "time", "card_id", "merchant", "category", "amount"]
# 90 days before the first alert (2020-06-21), so every alert has a full card history.
HISTORY_START = "2020-03-01"


def main() -> None:
    alerts = pd.read_json(AWS_ML / "evals/golden/transactions.jsonl", lines=True, dtype={"txn_id": str})
    alerts = alerts[ALERT_COLUMNS].assign(time=lambda d: pd.to_datetime(d.time))
    history = pd.concat(
        pd.read_parquet(AWS_ML / f"datasets/clean/{name}.parquet", columns=HISTORY_COLUMNS)
        for name in ("train", "test")
    )
    history = history[history.card_id.isin(alerts.card_id) & (history.time >= HISTORY_START)]
    out = ROOT / "data"
    out.mkdir(exist_ok=True)
    alerts.to_parquet(out / "alerts.parquet", index=False)
    history.sort_values("time").to_parquet(out / "history.parquet", index=False)
    print(f"{len(alerts)} alerts, {len(history)} history rows -> {out}")


if __name__ == "__main__":
    main()
