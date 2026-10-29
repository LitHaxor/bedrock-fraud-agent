import pytest

from fraud_agent import data, guidelines


def test_alert_facts_hide_the_outcome_and_round(tiny_data):
    facts = data.alert_facts("t1")
    assert "is_fraud" not in facts and "split" not in facts
    assert facts["time"] == "Sunday 2020-06-21 23:21"
    assert facts["amount"] == 1128.26
    assert facts["amount_vs_30d_mean"] == 14.5
    assert facts["category_fraud_rate_pct"] == 1.76
    assert facts["minutes_since_previous"] == 43


def test_card_summary_uses_only_the_90_days_before_the_alert(tiny_data):
    summary = data.card_summary("t1")
    assert summary["transactions"] == 3
    assert summary["max_amount"] == 60.0
    assert summary["night_share_pct"] == 66.7
    assert summary["used_this_merchant_before"] is True
    assert [t["amount"] for t in summary["last_transactions"]] == [40.0, 60.0, 20.0]


def test_card_summary_with_no_history(tiny_data):
    assert data.card_summary("t2") == {"days": 90, "transactions": 0}


def test_unknown_alert_names_the_id(tiny_data):
    with pytest.raises(ValueError, match="nope"):
        data.alert_facts("nope")


def test_guideline_search_finds_night_spend():
    found = guidelines.search("night time spend")
    assert found and "Night" in found[0]["heading"]


def test_guideline_search_with_no_match():
    assert guidelines.search("zzz qqq") == []
