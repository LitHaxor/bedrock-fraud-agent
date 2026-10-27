from bedrock_agentcore import BedrockAgentCoreApp

from fraud_agent.agents import setup_tracing, triage_alert

app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload: dict) -> dict:
    return triage_alert(payload["txn_id"])


if __name__ == "__main__":
    setup_tracing()
    app.run()
