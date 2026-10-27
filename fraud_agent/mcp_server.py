from mcp.server.mcpserver import MCPServer

from fraud_agent import data, guidelines

server = MCPServer("fraud-tools")


@server.tool()
def get_alert(txn_id: str) -> dict:
    """The held card transaction and the facts computed for it."""
    return data.alert_facts(txn_id)


@server.tool()
def card_history(txn_id: str, days: int = 90) -> dict:
    """What the same card did in the days before the held transaction."""
    return data.card_summary(txn_id, days)


@server.tool()
def search_guidelines(query: str) -> list[dict]:
    """The bank's fraud guideline sections that best match the query."""
    return guidelines.search(query)


if __name__ == "__main__":
    server.run()
