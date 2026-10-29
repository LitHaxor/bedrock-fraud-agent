import asyncio
import json

from fraud_agent.agents import tools_client
from fraud_agent.mcp_server import server

TOOLS = {"get_alert", "card_history", "search_guidelines"}


def test_server_lists_the_three_tools():
    assert {t.name for t in asyncio.run(server.list_tools())} == TOOLS


def test_agent_side_client_reaches_the_server_over_stdio(tiny_data):
    with tools_client() as client:
        assert {t.tool_name for t in client.list_tools_sync()} == TOOLS
        result = client.call_tool_sync("call-1", "get_alert", {"txn_id": "t1"})
        assert result["status"] == "success"
        assert json.loads(result["content"][0]["text"])["amount"] == 1128.26
        missing = client.call_tool_sync("call-2", "get_alert", {"txn_id": "nope"})
        assert missing["status"] == "error"
