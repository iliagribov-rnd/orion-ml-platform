"""MCP tool: corpus_search — semantic search over a corpus via Gateway /v1/search.

Регистрируется в едином FastMCP-сервере (см. mcp_servers/server.py).
"""

import httpx
from mcp.server.fastmcp import FastMCP

from common.settings import settings


def register(mcp: FastMCP) -> None:
    @mcp.tool()
    async def corpus_search(
        corpus_id: str, query: str, top_k: int = 5, mode: str = "hybrid"
    ) -> str:
        """Search for relevant text chunks in a document corpus by semantic query."""
        gateway = str(settings.gateway_base_url).rstrip("/")
        async with httpx.AsyncClient(timeout=30.0, trust_env=False) as client:
            resp = await client.post(
                f"{gateway}/v1/search",
                json={"corpus_id": corpus_id, "query": query, "top_k": top_k, "mode": mode},
            )
            resp.raise_for_status()
        results = resp.json()["results"]
        if not results:
            return "No results found."
        return "\n".join(
            f"[{i}] score={r['score']:.3f}\n{r['text']}\n"
            for i, r in enumerate(results, 1)
        )
