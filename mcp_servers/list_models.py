"""MCP tool: list_corpora — returns available corpora with doc/chunk counts.

Регистрируется в едином FastMCP-сервере (см. mcp_servers/server.py).
"""

import json

import asyncpg
from mcp.server.fastmcp import FastMCP

from common.settings import settings


def register(mcp: FastMCP) -> None:
    @mcp.tool()
    async def list_corpora() -> str:
        """List all available document corpora with their document and chunk counts."""
        dsn = settings.database_url.replace("postgresql+asyncpg://", "postgresql://")
        conn = await asyncpg.connect(dsn)
        try:
            rows = await conn.fetch("""
                SELECT
                    c.name,
                    c.id::text AS corpus_id,
                    COUNT(DISTINCT d.id) AS documents,
                    COUNT(ch.id) AS chunks
                FROM corpora c
                LEFT JOIN documents d ON d.corpus_id = c.id
                LEFT JOIN chunks ch ON ch.document_id = d.id
                GROUP BY c.id, c.name
                ORDER BY c.created_at DESC
            """)
        finally:
            await conn.close()

        if not rows:
            return "No corpora found."
        result = [
            {
                "name": r["name"],
                "corpus_id": r["corpus_id"],
                "documents": r["documents"],
                "chunks": r["chunks"],
            }
            for r in rows
        ]
        return json.dumps(result, indent=2, ensure_ascii=False)
