"""CricAtlas as an MCP server, so other AI apps can use it as a tool.

MCP (Model Context Protocol) lets an AI app such as Claude Desktop or Claude
Code call these three tools:

- ``ask_cricatlas``: ask CricAtlas a question and get its full answer.
- ``describe_records``: the tables, columns and definitions in the records.
- ``run_sql``: one read-only query, with the same limits as the AI search.

With ``describe_records`` and ``run_sql`` the other AI can calculate an answer
itself and compare it with the CricAtlas answer. A person must still confirm
each difference before calling it a CricAtlas mistake.

Install: ``pip install "mcp==2.3.0"``. Run: ``python -m scripts.mcp_server``.
Add to Claude Code (from the repository folder):
``claude mcp add cricatlas -- python -m scripts.mcp_server``.
The AI search (paid Gemini calls) stays off unless the AI app's MCP settings
set ``MULTIFORMAT_INVESTIGATION_ENABLED=true``.
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("MULTIFORMAT_INVESTIGATION_ENABLED", "false")

MAX_ROWS = 50


def _records_path() -> Path:
    from backend.app.config import resolve_records_path

    return resolve_records_path(ROOT)


@lru_cache
def _database():
    from backend.app.multiformat.investigation import ReadOnlyDatabase

    return ReadOnlyDatabase(_records_path())


def ask_cricatlas(question: str) -> dict[str, Any]:
    """Ask CricAtlas one cricket question. Returns its answer text, tables and the SQL it used."""
    from backend.app.bootstrap import get_services

    reply = get_services()["chat_service"].reply(question, [])
    response = reply.query_response
    return {
        "answer": reply.message,
        "status": response.status.value if response else reply.mode,
        "tables": [
            {"title": table.title, "columns": table.columns, "rows": table.rows[:MAX_ROWS]}
            for table in (response.tables if response else [])
        ],
        "sql": [query.sql for query in (response.evidence_queries if response else [])],
    }


def describe_records() -> str:
    """Describe the cricket records: tables, columns, coverage and CricAtlas definitions (the same text Gemini gets)."""
    from backend.app.multiformat.investigation_knowledge import build_knowledge_pack

    return build_knowledge_pack(_records_path())


def run_sql(sql: str) -> dict[str, Any]:
    """Run one read-only SELECT on the cricket records (max 200 rows, 20 seconds)."""
    result = _database().run(sql)
    if result.error:
        return {"error": result.error}
    return {"columns": result.columns, "rows": result.rows}


def create_server():
    from mcp.server.mcpserver import MCPServer

    server = MCPServer("CricAtlas", instructions="Cricket statistics from ball-by-ball records.")
    for tool in (ask_cricatlas, describe_records, run_sql):
        server.tool()(tool)
    return server


if __name__ == "__main__":
    create_server().run()
