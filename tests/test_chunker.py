"""Pure unit tests for the structured Markdown chunker."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from procurement_agent.chunker import (
    DocumentChunk,
    chunk_markdown,
    chunk_markdown_file,
    extract_clause_id,
    load_corpus_chunks,
    parse_frontmatter,
)

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"


def test_load_all_seven_corpus_markdown_files_successfully() -> None:
    chunks = load_corpus_chunks(CORPUS_DIR)
    assert len(chunks) >= 30

    doc_ids = {c.doc_id for c in chunks}
    assert doc_ids == {
        "POL-PROC-2026",
        "POL-PROC-2024",
        "POL-SUP-2026",
        "POL-BID-2026",
        "POL-CON-2026",
        "POL-FAQ-2026",
        "SAMPLE-RFQ-018",
    }

    # Every chunk_id must be globally unique and deterministic across runs.
    chunk_ids = [c.chunk_id for c in chunks]
    assert len(chunk_ids) == len(set(chunk_ids))
    assert chunk_ids == [c.chunk_id for c in load_corpus_chunks(CORPUS_DIR)]


def test_active_and_deprecated_status_preserved_accurately() -> None:
    chunks = load_corpus_chunks(CORPUS_DIR)
    deprecated_chunks = [c for c in chunks if c.status == "deprecated"]
    active_chunks = [c for c in chunks if c.status == "active"]

    assert deprecated_chunks, "Expected deprecated chunks from 2024 policy"
    assert all(c.doc_id == "POL-PROC-2024" for c in deprecated_chunks)
    assert all(c.doc_id != "POL-PROC-2024" for c in active_chunks)


def test_policy_clause_hierarchy_and_embedding_context() -> None:
    chunks = chunk_markdown_file(CORPUS_DIR / "01-procurement-policy.md")
    by_clause = {c.clause_id: c for c in chunks}

    assert "3.1" in by_clause
    c31 = by_clause["3.1"]
    assert c31.chunk_id == "POL-PROC-2026::3.1::0"
    assert c31.doc_id == "POL-PROC-2026"
    assert c31.status == "active"
    assert c31.effective_date == "2026-01-01"
    assert c31.section_path == ("第三章 采购方式与金额阈值", "3.1 采购方式分级标准")
    assert "50 万元（含）及以上" in c31.content
    assert c31.embedding_text.startswith("【星辰智造采购管理办法（2026版） | 第三章 采购方式与金额阈值 | 3.1 采购方式分级标准】\n")


def test_faq_document_extracts_both_numeric_and_q_clauses() -> None:
    chunks = chunk_markdown_file(CORPUS_DIR / "06-compliance-redlines-and-faq.md")
    clause_ids = [c.clause_id for c in chunks]

    assert "1.1" in clause_ids
    assert "1.2" in clause_ids
    for q_num in range(1, 7):
        assert f"Q{q_num}" in clause_ids

    q1 = next(c for c in chunks if c.clause_id == "Q1")
    assert q1.chunk_id == "POL-FAQ-2026::Q1::0"
    assert q1.doc_type == "faq"
    assert "90 个自然日" in q1.content


def test_deprecated_policy_keeps_top_level_notice_and_old_thresholds() -> None:
    chunks = chunk_markdown_file(CORPUS_DIR / "02-procurement-policy-2024-deprecated.md")
    assert len(chunks) == 3
    assert chunks[0].clause_id is None
    assert "正式废止" in chunks[0].content
    assert [c.clause_id for c in chunks[1:]] == ["3.1", "4.1"]
    assert all(c.status == "deprecated" for c in chunks)


def test_sample_rfq_keeps_overview_and_intact_markdown_table() -> None:
    chunks = chunk_markdown_file(CORPUS_DIR / "07-sample-it-rfq-comparison.md")
    assert len(chunks) == 3
    assert all(c.doc_type == "sample_rfq" for c in chunks)
    assert all(c.clause_id is None for c in chunks)

    table_chunk = next(c for c in chunks if c.section_path == ("供应商报价与条款对比表",))
    assert "SUP-001" in table_chunk.content
    assert "SUP-003" in table_chunk.content
    assert "SUP-004" in table_chunk.content
    assert table_chunk.content.count("\n") >= 4


def test_long_section_splits_without_breaking_markdown_table() -> None:
    doc = """---
doc_id: TEST-DOC-01
doc_title: 测试制度
doc_type: policy
status: active
effective_date: 2026-01-01
---

# 测试制度

## 第一章 表格保护

### 1.1 长段落与表格
第一段说明文字用于测试超长切分边界，包含若干招采合规要求与审批流程说明。

| 编号 | 供应商 | 报价 | 备注 |
|---|---|---|---|
| SUP-001 | 华云数科有限公司 | 56.0 万元 | 满足全部核心技术指标要求 |
| SUP-003 | 迅捷智联科技有限公司 | 52.0 万元 | 黑名单测试条目不可拆分 |
| SUP-004 | 蓝鲸硬件科技有限公司 | 59.0 万元 | 超预算且预付比例超限 |

结尾补充说明文字用于验证表格之后的内容能够正常落入后续切块。
"""
    chunks = chunk_markdown(doc, source_file="test.md", max_chars=80)
    assert len(chunks) == 3
    assert [c.chunk_index for c in chunks] == [0, 1, 2]
    assert [c.chunk_id for c in chunks] == [
        "TEST-DOC-01::1.1::0",
        "TEST-DOC-01::1.1::1",
        "TEST-DOC-01::1.1::2",
    ]
    # Table stays completely intact in chunk 1 even though it exceeds max_chars=80.
    table_text = chunks[1].content
    assert "SUP-001" in table_text and "SUP-003" in table_text and "SUP-004" in table_text


def test_extract_clause_id_edge_cases() -> None:
    assert extract_clause_id(("第三章", "3.1 采购方式")) == "3.1"
    assert extract_clause_id(("第二章", "Q6：2024 版制度")) == "Q6"
    assert extract_clause_id(("供应商报价与条款对比表",)) is None
    assert extract_clause_id(()) is None


def test_parse_frontmatter_fail_fast_on_missing_or_invalid_fields() -> None:
    with pytest.raises(ValueError, match="Missing YAML frontmatter"):
        parse_frontmatter("# 无头部文档\n正文", source_file="bad.md")

    bad_status_doc = """---
doc_id: BAD-01
doc_title: 非法状态
doc_type: policy
status: archived
effective_date: 2026-01-01
---
正文
"""
    with pytest.raises(ValueError, match="Invalid frontmatter metadata"):
        parse_frontmatter(bad_status_doc, source_file="bad_status.md")

    with pytest.raises(ValueError, match="max_chars"):
        chunk_markdown(bad_status_doc, source_file="bad.md", max_chars=0)


def test_chunk_model_is_immutable() -> None:
    chunks = chunk_markdown_file(CORPUS_DIR / "02-procurement-policy-2024-deprecated.md")
    chunk: DocumentChunk = chunks[0]
    with pytest.raises(ValidationError):
        chunk.status = "active"  # type: ignore[misc]
