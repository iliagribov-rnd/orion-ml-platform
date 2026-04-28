"""Smoke tests that don't require running infra — verify core modules import
and pure helpers do what we expect."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
for p in [
    ROOT / "libs" / "common" / "src",
    ROOT / "services" / "gateway" / "src",
    ROOT / "services" / "inference" / "src",
    ROOT / "services" / "orchestrator" / "src",
    ROOT / "services" / "agent" / "src",
]:
    sys.path.insert(0, str(p))

# Avoid pulling .env defaults that might break in CI without those vars set.
os.environ.setdefault("DATABASE_URL", "postgresql+asyncpg://orion:orion@localhost:5432/orion")
os.environ.setdefault("REDIS_URL", "redis://localhost:6379")
os.environ.setdefault("KAFKA_BOOTSTRAP", "localhost:19092")


def test_settings_defaults():
    from common.settings import settings
    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert "8005" in str(settings.mcp_server_url)


def test_split_text_chunks_with_overlap():
    from orchestrator.consumer import CHUNK_OVERLAP, CHUNK_SIZE, split_text

    s = "x" * (CHUNK_SIZE * 2)
    chunks = split_text(s)
    assert len(chunks) >= 2
    assert all(len(c) <= CHUNK_SIZE for c in chunks)
    # последовательные чанки перекрываются на CHUNK_OVERLAP
    assert chunks[0][-CHUNK_OVERLAP:] == chunks[1][:CHUNK_OVERLAP]


def test_search_rrf_combines_ranks():
    from gateway.search import _rrf

    vec = [("c1", "d1", "t1"), ("c2", "d1", "t2")]
    ft = [("c2", "d1", "t2"), ("c3", "d2", "t3")]
    ranked = _rrf(vec, ft)
    ids = [r[0] for r in ranked]
    # c2 присутствует и в vector, и в fulltext — должен быть первым
    assert ids[0] == "c2"
    assert set(ids) == {"c1", "c2", "c3"}


def test_imports_modules():
    # Сервисные пакеты должны грузиться без поднятой инфры.
    import agent.graph  # noqa: F401
    import gateway.chat
    import gateway.ingest
    import gateway.search  # noqa: F401
    import inference.batcher  # noqa: F401
    import orchestrator.benchmark
    import orchestrator.consumer  # noqa: F401
