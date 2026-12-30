"""Schema and corpus-grounding integrity tests for the 30-question RAG eval dataset."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from procurement_agent.chunker import load_corpus_chunks

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "data" / "corpus"
EVAL_DATASET_PATH = PROJECT_ROOT / "data" / "eval" / "rag_eval_25.json"

EXPECTED_CATEGORIES = {
    "single_clause_fact",
    "cross_doc_synthesis",
    "deprecated_distractor",
    "exact_identifier",
    "colloquial_paraphrase",
    "out_of_scope_refusal",
}
REQUIRED_KEYS = {
    "id",
    "category",
    "question",
    "expected_chunk_ids",
    "forbidden_doc_ids",
    "should_refuse",
}


def test_eval_dataset_structure_and_category_balance() -> None:
    assert EVAL_DATASET_PATH.is_file(), f"Missing eval dataset: {EVAL_DATASET_PATH}"
    items = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    assert isinstance(items, list)
    assert len(items) == 30

    ids: list[str] = []
    categories: list[str] = []

    for item in items:
        assert isinstance(item, dict)
        assert REQUIRED_KEYS.issubset(item.keys()), f"Missing keys in {item.get('id')}"
        assert isinstance(item["id"], str) and item["id"].strip()
        assert isinstance(item["category"], str) and item["category"] in EXPECTED_CATEGORIES
        assert isinstance(item["question"], str) and item["question"].strip()
        assert isinstance(item["expected_chunk_ids"], list)
        assert isinstance(item["forbidden_doc_ids"], list)
        assert isinstance(item["should_refuse"], bool)

        ids.append(item["id"])
        categories.append(item["category"])

        if item["should_refuse"]:
            assert item["expected_chunk_ids"] == [], (
                f"Refusal question {item['id']} must have empty expected_chunk_ids"
            )
        else:
            assert len(item["expected_chunk_ids"]) >= 1, (
                f"Answerable question {item['id']} must list at least one expected_chunk_id"
            )
            assert len(set(item["expected_chunk_ids"])) == len(item["expected_chunk_ids"]), (
                f"Duplicate expected_chunk_ids in {item['id']}"
            )

        if item["category"] == "out_of_scope_refusal":
            assert item["should_refuse"] is True
        else:
            assert item["should_refuse"] is False

        if item["category"] == "deprecated_distractor":
            assert "POL-PROC-2024" in item["forbidden_doc_ids"], (
                f"Deprecated distractor {item['id']} must forbid POL-PROC-2024"
            )

    assert len(set(ids)) == 30, "Eval question IDs must be unique"
    counts = Counter(categories)
    assert set(counts.keys()) == EXPECTED_CATEGORIES
    assert all(count == 5 for count in counts.values()), f"Unbalanced categories: {counts}"


def test_eval_dataset_chunk_ids_exist_in_real_corpus_chunks() -> None:
    chunks = load_corpus_chunks(CORPUS_DIR)
    assert len(chunks) == 38

    chunks_by_id = {c.chunk_id: c for c in chunks}
    all_doc_ids = {c.doc_id for c in chunks}

    items = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    for item in items:
        forbidden_docs = set(item["forbidden_doc_ids"])
        for doc_id in forbidden_docs:
            assert doc_id in all_doc_ids, (
                f"{item['id']} references unknown forbidden_doc_id: {doc_id}"
            )

        for chunk_id in item["expected_chunk_ids"]:
            assert chunk_id in chunks_by_id, (
                f"{item['id']} references non-existent chunk_id: {chunk_id}"
            )
            chunk = chunks_by_id[chunk_id]
            assert chunk.status == "active", (
                f"{item['id']} expects non-active chunk {chunk_id} (status={chunk.status})"
            )
            assert chunk.doc_id not in forbidden_docs, (
                f"{item['id']} expects chunk from forbidden doc {chunk.doc_id}"
            )
