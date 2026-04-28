"""Orion MCP server — единый HTTP MCP-эндпоинт для всех тулзов.

Запуск:
    uv run --group mcp python -m mcp_servers.server

По умолчанию слушает http://localhost:8005/mcp/ (Streamable HTTP transport).
"""

from mcp.server.fastmcp import FastMCP

from mcp_servers import bench_model, corpus_search, list_models

mcp = FastMCP("orion-tools", host="0.0.0.0", port=8005)

corpus_search.register(mcp)
bench_model.register(mcp)
list_models.register(mcp)


if __name__ == "__main__":
    mcp.run(transport="streamable-http")
