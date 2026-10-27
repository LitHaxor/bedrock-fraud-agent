import hashlib
import os
import sys
from typing import Literal

from mcp import StdioServerParameters, stdio_client
from mcp.client.stdio import get_default_environment
from pydantic import BaseModel, Field
from strands import Agent
from strands.models import BedrockModel
from strands.telemetry import StrandsTelemetry
from strands.tools.mcp import MCPClient

from fraud_agent import data

MODEL_ID = os.environ.get("MODEL_ID", "global.anthropic.claude-opus-5-6")
REGION = os.environ.get("AWS_REGION", "eu-central-1")
ROUNDS = 2

INVESTIGATOR = """\
You triage a held card transaction for a bank's fraud analyst.
Use the tools: get_alert for the transaction, card_history for what the card did before it, and \
search_guidelines for the bank's rules on the signals you see.
Decide one of: block (the card is likely compromised), verify (ask the customer to confirm), \
clear (release the payment). Follow the guidelines on how signals stack.
Every reason must quote a number exactly as a tool returned it. Never state a number that no tool returned."""

REVIEWER = """\
You check a fraud investigator's case before it reaches the analyst.
Look up the facts yourself with the tools.
Reject the case if a reason states something the tools don't show, if a number is wrong, or if the decision \
doesn't follow the guidelines. Name each problem in one sentence. Approve only a case you would sign."""


class Case(BaseModel):
    decision: Literal["block", "verify", "clear"]
    reasons: list[str] = Field(description="Up to 4 short reasons, each quoting a number from the tools")
    note: str = Field(description="Two or three plain sentences for the analyst")


class Review(BaseModel):
    approved: bool
    problems: list[str] = Field(
        default_factory=list, description="One sentence per problem; empty if approved"
    )


def prompts_version() -> str:
    return hashlib.sha256((INVESTIGATOR + REVIEWER).encode()).hexdigest()[:8]


def tools_client() -> MCPClient:
    env = {**get_default_environment(), "DATA_DIR": str(data.DATA_DIR)}
    params = StdioServerParameters(command=sys.executable, args=["-m", "fraud_agent.mcp_server"], env=env)
    return MCPClient(lambda: stdio_client(params))


def make_agents(tools: list, model_id: str = MODEL_ID) -> tuple[Agent, Agent]:
    model = BedrockModel(model_id=model_id, region_name=REGION)
    return (
        Agent(
            model=model, tools=tools, system_prompt=INVESTIGATOR, name="investigator", callback_handler=None
        ),
        Agent(model=model, tools=tools, system_prompt=REVIEWER, name="reviewer", callback_handler=None),
    )


def triage(txn_id: str, investigator, reviewer) -> dict:
    """Investigate, review, and send the case back once if the reviewer rejects it."""
    prompt = f"Triage alert {txn_id}."
    for round_ in range(1, ROUNDS + 1):
        case = investigator(prompt, structured_output_model=Case)
        review = reviewer(
            f"Alert {txn_id}. The investigator's case:\n{case.structured_output.model_dump_json()}",
            structured_output_model=Review,
        )
        if review.structured_output.approved:
            break
        prompt = (
            f"A reviewer sent your case back with these problems: {review.structured_output.problems}. "
            f"Fix them and triage alert {txn_id} again."
        )
    # Each agent's usage accumulates over its calls, so the last result holds the total.
    usage = [case.metrics.accumulated_usage, review.metrics.accumulated_usage]
    return {
        "txn_id": txn_id,
        **case.structured_output.model_dump(),
        "approved": review.structured_output.approved,
        "problems": review.structured_output.problems,
        "rounds": round_,
        "input_tokens": sum(u["inputTokens"] for u in usage),
        "output_tokens": sum(u["outputTokens"] for u in usage),
    }


def triage_alert(txn_id: str) -> dict:
    with tools_client() as client:
        return triage(txn_id, *make_agents(client.list_tools_sync()))


def setup_tracing() -> None:
    if os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        StrandsTelemetry().setup_otlp_exporter()
