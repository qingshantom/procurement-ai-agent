"""Runtime import smoke tests for Project A core RAG and Agent stack."""

from __future__ import annotations

import importlib
import sys

CORE_MODULES = (
    "procurement_agent",
    "fastapi",
    "uvicorn",
    "pydantic",
    "openai",
    "langgraph.graph",
    "qdrant_client",
    "fastembed",
    "rank_bm25",
    "jieba",
    "pypdf",
)


def test_python_version_supported() -> None:
    assert sys.version_info >= (3, 12)


def test_all_core_rag_and_agent_modules_import_cleanly() -> None:
    for module_name in CORE_MODULES:
        mod = importlib.import_module(module_name)
        assert mod is not None, f"Failed to import {module_name}"


def test_qdrant_in_memory_client_constructs() -> None:
    from qdrant_client import QdrantClient

    client = QdrantClient(":memory:")
    assert client.get_collections().collections == []
    client.close()
