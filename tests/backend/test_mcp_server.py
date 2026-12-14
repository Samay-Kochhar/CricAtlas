import asyncio

import pytest

from scripts import mcp_server
from tests.backend.multiformat_fixture import build_fixture_db


@pytest.fixture
def records(tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIFORMAT_DUCKDB_PATH", str(build_fixture_db(tmp_path)))
    mcp_server._database.cache_clear()
    yield
    mcp_server._database.cache_clear()


def test_run_sql_reads_the_records(records):
    result = mcp_server.run_sql("SELECT count(*) AS balls FROM analytics.deliveries")

    assert result["columns"] == ["balls"]
    assert result["rows"][0][0] > 0


def test_run_sql_refuses_to_change_the_records(records):
    result = mcp_server.run_sql("DELETE FROM analytics.deliveries")

    assert result["error"].startswith("rejected:")


def test_mcp_server_offers_three_tools():
    pytest.importorskip("mcp")
    tools = asyncio.run(mcp_server.create_server().list_tools())

    assert sorted(tool.name for tool in tools) == ["ask_cricatlas", "describe_records", "run_sql"]
