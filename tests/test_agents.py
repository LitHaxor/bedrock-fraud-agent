from conftest import reply

from fraud_agent.agents import Case, Review, make_agents, triage

CASE = Case(decision="block", reasons=["Amount 1128.26 is 14.5 times the 30-day mean"], note="Likely fraud.")


class Scripted:
    """Answers each call with the next scripted output and remembers the prompts."""

    def __init__(self, *outputs):
        self.outputs, self.prompts = list(outputs), []

    def __call__(self, prompt, structured_output_model):
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_approved_case_is_reviewed_once():
    investigator = Scripted(reply(CASE))
    reviewer = Scripted(reply(Review(approved=True)))
    result = triage("t1", investigator, reviewer)
    assert result["decision"] == "block" and result["approved"] and result["rounds"] == 1
    assert "t1" in reviewer.prompts[0] and "1128.26" in reviewer.prompts[0]


def test_rejected_case_goes_back_once_with_the_problems():
    investigator = Scripted(reply(CASE), reply(CASE.model_copy(update={"decision": "verify"}), 300, 30))
    reviewer = Scripted(
        reply(Review(approved=False, problems=["Only one strong signal."])), reply(Review(approved=True))
    )
    result = triage("t1", investigator, reviewer)
    assert "Only one strong signal." in investigator.prompts[1]
    assert result["decision"] == "verify" and result["approved"] and result["rounds"] == 2
    assert result["input_tokens"] == 400 and result["output_tokens"] == 40


def test_case_rejected_twice_reaches_the_analyst_unapproved():
    investigator = Scripted(reply(CASE), reply(CASE))
    reviewer = Scripted(
        reply(Review(approved=False, problems=["a"])), reply(Review(approved=False, problems=["b"]))
    )
    result = triage("t1", investigator, reviewer)
    assert result["approved"] is False and result["problems"] == ["b"] and result["rounds"] == 2


def test_make_agents_builds_both_agents_without_calling_aws():
    investigator, reviewer = make_agents([])
    assert (investigator.name, reviewer.name) == ("investigator", "reviewer")


def test_agentcore_entrypoint_triages_the_alert_it_is_given(monkeypatch):
    from fraud_agent import app

    monkeypatch.setattr(app, "triage_alert", lambda txn_id: {"txn_id": txn_id, "decision": "verify"})
    assert app.invoke({"txn_id": "t1"}) == {"txn_id": "t1", "decision": "verify"}
