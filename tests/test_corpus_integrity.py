"""Integrity, schema, and hygiene tests for the fictional procurement corpus."""

from __future__ import annotations

import json
from pathlib import Path

CORPUS_DIR = Path(__file__).resolve().parents[1] / "data" / "corpus"

EXPECTED_FILES = (
    "01-procurement-policy.md",
    "02-procurement-policy-2024-deprecated.md",
    "03-supplier-management-policy.md",
    "04-bidding-evaluation-rules.md",
    "05-contract-payment-sla.md",
    "06-compliance-redlines-and-faq.md",
    "07-sample-it-rfq-comparison.md",
    "08-suppliers-and-budgets.json",
)

FORBIDDEN_REAL_TERMS = ("平安证券", "sk-", "DEEPSEEK_API_KEY=")


def test_all_expected_corpus_files_exist_and_listed_in_manifest() -> None:
    manifest_text = (CORPUS_DIR / "MANIFEST.md").read_text(encoding="utf-8")
    for filename in EXPECTED_FILES:
        path = CORPUS_DIR / filename
        assert path.is_file(), f"Missing corpus file: {filename}"
        assert path.stat().st_size > 200, f"Corpus file unexpectedly small: {filename}"
        assert filename in manifest_text, f"File missing from MANIFEST.md: {filename}"


def test_markdown_corpus_files_have_required_frontmatter() -> None:
    required_keys = ("doc_id:", "doc_title:", "doc_type:", "status:", "effective_date:")
    md_files = [f for f in EXPECTED_FILES if f.endswith(".md")]
    for filename in md_files:
        text = (CORPUS_DIR / filename).read_text(encoding="utf-8")
        assert text.startswith("---\n"), f"Missing YAML frontmatter in {filename}"
        header = text.split("---\n", 2)[1]
        for key in required_keys:
            assert key in header, f"Missing frontmatter key {key} in {filename}"


def test_corpus_contains_both_active_and_deprecated_policies() -> None:
    active_policy = (CORPUS_DIR / "01-procurement-policy.md").read_text(encoding="utf-8")
    deprecated_policy = (
        CORPUS_DIR / "02-procurement-policy-2024-deprecated.md"
    ).read_text(encoding="utf-8")
    assert "status: active" in active_policy
    assert "status: deprecated" in deprecated_policy


def test_ledger_json_structure_and_budget_consistency() -> None:
    ledger = json.loads(
        (CORPUS_DIR / "08-suppliers-and-budgets.json").read_text(encoding="utf-8")
    )
    suppliers = ledger["suppliers"]
    budgets = ledger["department_budgets"]

    assert len(suppliers) == 5
    supplier_by_code = {item["supplier_code"]: item for item in suppliers}
    assert supplier_by_code["SUP-003"]["status"] == "blacklisted"
    assert supplier_by_code["SUP-004"]["grade"] == "C"
    assert supplier_by_code["SUP-004"]["single_order_limit_wan"] == 20

    assert len(budgets) == 3
    for dept in budgets:
        expected_remaining = round(dept["annual_budget_wan"] - dept["spent_wan"], 2)
        assert dept["remaining_wan"] == expected_remaining


def test_corpus_contains_no_real_employer_or_secret_patterns() -> None:
    for path in CORPUS_DIR.iterdir():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for forbidden in FORBIDDEN_REAL_TERMS:
            assert forbidden not in text, f"Forbidden term {forbidden!r} found in {path.name}"
