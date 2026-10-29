from types import SimpleNamespace

import pandas as pd
import pytest

from fraud_agent import data


def alert(txn_id, card_id, time, is_fraud, split="holdout", **overrides):
    row = {
        "txn_id": txn_id,
        "time": pd.Timestamp(time),
        "card_id": card_id,
        "merchant": "Kuhic LLC",
        "category": "shopping_net",
        "amount": 1128.26,
        "category_fraud_rate": 0.017561,
        "amount_mean_30d": 78.075,
        "amount_ratio_30d": 14.4509,
        "txn_count_1h": 1,
        "txn_count_24h": 3,
        "seconds_since_last": 2569.0,
        "is_fraud": is_fraud,
        "split": split,
    }
    return {**row, **overrides}


@pytest.fixture(autouse=True)
def no_real_aws(monkeypatch):
    monkeypatch.delenv("AWS_PROFILE", raising=False)
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN"):
        monkeypatch.setenv(name, "testing")


@pytest.fixture
def tiny_data(tmp_path, monkeypatch):
    alerts = pd.DataFrame(
        [
            alert("t1", "card_0001", "2020-06-21 23:21", 1),
            alert("t2", "card_0002", "2020-06-22 12:00", 0, category="grocery_pos"),
            alert("t3", "card_0003", "2020-07-01 02:10", 1),
            alert("t4", "card_0004", "2020-07-02 09:30", 0),
            alert("t5", "card_0005", "2020-07-03 10:00", 1, split="dev"),
        ]
    )
    history = pd.DataFrame(
        {
            "txn_id": ["h1", "h2", "h3", "h4", "h5"],
            "time": pd.to_datetime(
                [
                    "2020-01-01 10:00",
                    "2020-05-01 23:30",
                    "2020-06-01 12:00",
                    "2020-06-21 22:00",
                    "2020-06-22 10:00",
                ]
            ),
            "card_id": ["card_0001"] * 5,
            "merchant": ["Old Shop", "Night Bar", "Kuhic LLC", "Grocer", "After Alert"],
            "category": ["misc_pos", "food_dining", "shopping_net", "grocery_pos", "misc_pos"],
            "amount": [10.0, 40.0, 60.0, 20.0, 999.0],
        }
    )
    alerts.to_parquet(tmp_path / "alerts.parquet", index=False)
    history.to_parquet(tmp_path / "history.parquet", index=False)
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    data.alerts.cache_clear()
    data.history.cache_clear()
    yield tmp_path
    data.alerts.cache_clear()
    data.history.cache_clear()


def reply(output, input_tokens=100, output_tokens=10):
    """What a Strands agent call returns, as far as triage reads it."""
    usage = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
        "totalTokens": input_tokens + output_tokens,
    }
    return SimpleNamespace(structured_output=output, metrics=SimpleNamespace(accumulated_usage=usage))
