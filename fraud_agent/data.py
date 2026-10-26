import os
from functools import cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT / "data"))


@cache
def alerts() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "alerts.parquet").set_index("txn_id")


@cache
def history() -> pd.DataFrame:
    return pd.read_parquet(DATA_DIR / "history.parquet")


def _alert(txn_id: str) -> pd.Series:
    if txn_id not in alerts().index:
        raise ValueError(f"No alert with id {txn_id!r}")
    return alerts().loc[txn_id]


def alert_facts(txn_id: str) -> dict:
    """The held transaction and its computed facts. Never the outcome."""
    a = _alert(txn_id)
    return {
        "txn_id": txn_id,
        "card_id": a.card_id,
        "time": a.time.strftime("%A %Y-%m-%d %H:%M"),
        "merchant": a.merchant,
        "category": a.category,
        "amount": round(float(a.amount), 2),
        "card_mean_amount_30d": round(float(a.amount_mean_30d), 2),
        "amount_vs_30d_mean": round(float(a.amount_ratio_30d), 1),
        "category_fraud_rate_pct": round(100 * float(a.category_fraud_rate), 2),
        "transactions_last_1h": int(a.txn_count_1h),
        "transactions_last_24h": int(a.txn_count_24h),
        "minutes_since_previous": round(float(a.seconds_since_last) / 60),
    }


def card_summary(txn_id: str, days: int = 90) -> dict:
    """What the same card did in the days before the held transaction."""
    a = _alert(txn_id)
    h = history()
    h = h[(h.card_id == a.card_id) & (h.time < a.time) & (h.time >= a.time - pd.Timedelta(days=days))]
    if h.empty:
        return {"days": days, "transactions": 0}
    night = (h.time.dt.hour >= 22) | (h.time.dt.hour < 4)
    return {
        "days": days,
        "transactions": len(h),
        "mean_amount": round(float(h.amount.mean()), 2),
        "max_amount": round(float(h.amount.max()), 2),
        "night_share_pct": round(100 * float(night.mean()), 1),
        "used_this_merchant_before": bool((h.merchant == a.merchant).any()),
        "used_this_category_before": bool((h.category == a.category).any()),
        "top_categories": {k: int(v) for k, v in h.category.value_counts().head(3).items()},
        "last_transactions": [
            {"time": t.strftime("%Y-%m-%d %H:%M"), "category": c, "amount": round(float(x), 2)}
            for t, c, x in h.tail(5)[["time", "category", "amount"]].itertuples(index=False)
        ],
    }
