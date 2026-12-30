"""Structured Markdown chunker preserving document metadata, hierarchy, and clause IDs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DocType = Literal["policy", "faq", "sample_rfq"]
DocStatus = Literal["active", "deprecated"]

DEFAULT_MAX_CHARS = 600
SKIPPED_MARKDOWN_FILES = frozenset({"MANIFEST.md"})

_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
_CLAUSE_NUM_RE = re.compile(r"^(\d+(?:\.\d+)+)(?:\s|$|[:：、.])")
_CLAUSE_FAQ_RE = re.compile(r"^(Q\d+)(?:\s|$|[:：、.])")


class DocumentMetadata(BaseModel):
    """Validated frontmatter header for a corpus Markdown document."""

    model_config = ConfigDict(frozen=True)

    doc_id: str = Field(min_length=1)
    doc_title: str = Field(min_length=1)
    doc_type: DocType
    status: DocStatus
    effective_date: str = Field(min_length=1)
    version: str | None = None
    deprecated_date: str | None = None
    source_file: str = Field(min_length=1)


class DocumentChunk(BaseModel):
    """Immutable retrieval unit carrying full citation and filtering metadata."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    doc_id: str = Field(min_length=1)
    doc_title: str = Field(min_length=1)
    doc_type: DocType
    status: DocStatus
    effective_date: str = Field(min_length=1)
    source_file: str = Field(min_length=1)
    section_path: tuple[str, ...]
    clause_id: str | None = None
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    embedding_text: str = Field(min_length=1)


def parse_frontmatter(raw_text: str, *, source_file: str) -> tuple[DocumentMetadata, str]:
    """Parse leading YAML frontmatter (`--- ... ---`) and return (metadata, markdown_body)."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.startswith("---\n"):
        raise ValueError(f"Missing YAML frontmatter opening delimiter in {source_file}")

    end_marker = "\n---\n"
    end_idx = normalized.find(end_marker, 4)
    if end_idx != -1:
        header_block = normalized[4:end_idx]
        body = normalized[end_idx + len(end_marker) :]
    elif normalized.endswith("\n---"):
        header_block = normalized[4:-4]
        body = ""
    else:
        raise ValueError(f"Missing YAML frontmatter closing delimiter in {source_file}")

    fields: dict[str, str] = {"source_file": source_file}
    for line_no, raw_line in enumerate(header_block.splitlines(), start=2):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"Malformed frontmatter line {line_no} in {source_file}: {raw_line!r}")
        key, value = line.split(":", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        fields[key] = value

    try:
        metadata = DocumentMetadata(**fields)
    except ValidationError as exc:
        raise ValueError(f"Invalid frontmatter metadata in {source_file}: {exc}") from exc

    return metadata, body


def extract_clause_id(section_path: tuple[str, ...]) -> str | None:
    """Extract numeric clause IDs (e.g. '3.1') or FAQ IDs (e.g. 'Q1') from the leaf heading."""
    if not section_path:
        return None
    leaf = section_path[-1].strip()
    num_match = _CLAUSE_NUM_RE.match(leaf)
    if num_match:
        return num_match.group(1)
    faq_match = _CLAUSE_FAQ_RE.match(leaf)
    if faq_match:
        return faq_match.group(1)
    return None


def _split_into_sections(body: str) -> list[tuple[tuple[str, ...], str]]:
    """Walk Markdown lines with a 3-level heading stack and emit (section_path, text) pairs."""
    h1: str | None = None
    h2: str | None = None
    h3: str | None = None
    buffer: list[str] = []
    sections: list[tuple[tuple[str, ...], str]] = []
    in_code_fence = False

    def current_path() -> tuple[str, ...]:
        sub = tuple(h for h in (h2, h3) if h)
        if sub:
            return sub
        return (h1,) if h1 else ()

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            sections.append((current_path(), text))
        buffer.clear()

    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            buffer.append(line)
            continue

        if not in_code_fence:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                if level == 1:
                    h1, h2, h3 = title, None, None
                elif level == 2:
                    h2, h3 = title, None
                else:
                    h3 = title
                continue

        buffer.append(line)

    flush()
    return sections


def _group_atomic_blocks(section_text: str) -> list[tuple[str, bool]]:
    """Split section text into (block_text, is_table) preserving Markdown tables as atomic units."""
    blocks: list[tuple[str, bool]] = []
    current_lines: list[str] = []
    current_is_table: bool | None = None

    def flush() -> None:
        nonlocal current_is_table
        if current_lines:
            text = "\n".join(current_lines).strip()
            if text:
                blocks.append((text, bool(current_is_table)))
            current_lines.clear()
        current_is_table = None

    for line in section_text.splitlines():
        stripped = line.strip()
        if not stripped:
            flush()
            continue

        is_table_line = stripped.startswith("|")
        if current_is_table is not None and is_table_line != current_is_table:
            flush()

        current_is_table = is_table_line
        current_lines.append(line)

    flush()
    return blocks


def _split_long_section(section_text: str, max_chars: int) -> list[str]:
    """Split a section into chunks <= max_chars without ever breaking a Markdown table."""
    if len(section_text) <= max_chars:
        return [section_text]

    raw_blocks = _group_atomic_blocks(section_text)
    units: list[str] = []
    for block_text, is_table in raw_blocks:
        if is_table or len(block_text) <= max_chars:
            units.append(block_text)
            continue
        # Non-table block longer than max_chars: split by lines (e.g. long bullet list).
        line_buf: list[str] = []
        line_len = 0
        for line in block_text.splitlines():
            added = len(line) + (1 if line_buf else 0)
            if line_buf and line_len + added > max_chars:
                units.append("\n".join(line_buf))
                line_buf = [line]
                line_len = len(line)
            else:
                line_buf.append(line)
                line_len += added
        if line_buf:
            units.append("\n".join(line_buf))

    chunks: list[str] = []
    packed: list[str] = []
    packed_len = 0
    for unit in units:
        sep_len = 2 if packed else 0
        if packed and packed_len + sep_len + len(unit) > max_chars:
            chunks.append("\n\n".join(packed))
            packed = [unit]
            packed_len = len(unit)
        else:
            packed.append(unit)
            packed_len += sep_len + len(unit)
    if packed:
        chunks.append("\n\n".join(packed))

    return chunks


def build_embedding_text(doc_title: str, section_path: tuple[str, ...], content: str) -> str:
    """Inject document title and section breadcrumb ahead of body content for retrieval."""
    header_parts = [doc_title]
    for part in section_path:
        if part != doc_title:
            header_parts.append(part)
    breadcrumb = " | ".join(header_parts)
    return f"【{breadcrumb}】\n{content}"


_build_embedding_text = build_embedding_text


def chunk_markdown(
    raw_text: str,
    *,
    source_file: str,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[DocumentChunk]:
    """Parse and chunk a single Markdown document with full metadata."""
    if max_chars <= 0:
        raise ValueError(f"max_chars must be positive, got {max_chars}")

    metadata, body = parse_frontmatter(raw_text, source_file=source_file)
    sections = _split_into_sections(body)

    chunks: list[DocumentChunk] = []
    seen_ids: set[str] = set()

    for section_seq, (section_path, section_text) in enumerate(sections, start=1):
        clause_id = extract_clause_id(section_path)
        key_part = clause_id if clause_id is not None else f"s{section_seq}"
        pieces = _split_long_section(section_text, max_chars=max_chars)

        for chunk_index, piece in enumerate(pieces):
            chunk_id = f"{metadata.doc_id}::{key_part}::{chunk_index}"
            if chunk_id in seen_ids:
                chunk_id = f"{metadata.doc_id}::s{section_seq}-{key_part}::{chunk_index}"
            seen_ids.add(chunk_id)

            chunks.append(
                DocumentChunk(
                    chunk_id=chunk_id,
                    doc_id=metadata.doc_id,
                    doc_title=metadata.doc_title,
                    doc_type=metadata.doc_type,
                    status=metadata.status,
                    effective_date=metadata.effective_date,
                    source_file=metadata.source_file,
                    section_path=section_path,
                    clause_id=clause_id,
                    chunk_index=chunk_index,
                    content=piece,
                    embedding_text=_build_embedding_text(
                        metadata.doc_title, section_path, piece
                    ),
                )
            )

    return chunks


def chunk_markdown_file(path: Path, *, max_chars: int = DEFAULT_MAX_CHARS) -> list[DocumentChunk]:
    """Read a UTF-8 Markdown file from disk and return its structured chunks."""
    raw_text = path.read_text(encoding="utf-8")
    return chunk_markdown(raw_text, source_file=path.name, max_chars=max_chars)


def load_corpus_chunks(
    corpus_dir: Path,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
) -> list[DocumentChunk]:
    """Load and chunk all knowledge-base Markdown files in a directory (skipping MANIFEST.md)."""
    if not corpus_dir.is_dir():
        raise ValueError(f"Corpus directory does not exist: {corpus_dir}")

    chunks: list[DocumentChunk] = []
    for path in sorted(corpus_dir.glob("*.md")):
        if path.name in SKIPPED_MARKDOWN_FILES:
            continue
        chunks.extend(chunk_markdown_file(path, max_chars=max_chars))
    return chunks
