"""Deterministic citation quote grounding helpers shared across QA, RFQ, and Agent."""

from __future__ import annotations

import re

_MARKDOWN_DECOR_RE = re.compile(r"[*`]+")
_WHITESPACE_RE = re.compile(r"\s+")
_ELLIPSIS_SPLIT_RE = re.compile(r"(?:\.{3,}|…+)")
_NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?%?")
_EDGE_PUNCT = "。，、；：！？,;:!?\"'“”‘’()[]《》-—"

_PUNCT_TRANSLATION = str.maketrans(
    {
        "（": "(",
        "）": ")",
        "【": "[",
        "】": "]",
        "：": ":",
        "，": ",",
        "；": ";",
        "％": "%",
    }
)


def normalize_grounding_text(text: str) -> str:
    """Normalize benign formatting noise (Markdown bold/backticks, spaces, fullwidth punct)."""
    cleaned = _MARKDOWN_DECOR_RE.sub("", text)
    cleaned = cleaned.translate(_PUNCT_TRANSLATION)
    return _WHITESPACE_RE.sub("", cleaned)


def _find_boundary_safe_match(haystack: str, needle: str, start: int = 0) -> int:
    """Find ``needle`` in ``haystack`` without slicing through an adjacent numeric token."""
    pos = start
    while True:
        idx = haystack.find(needle, pos)
        if idx == -1:
            return -1
        left_ok = True
        right_ok = True
        if (
            needle[0].isdigit()
            and idx > 0
            and (haystack[idx - 1].isdigit() or haystack[idx - 1] == ".")
        ):
            left_ok = False
        end_idx = idx + len(needle)
        if (
            needle[-1].isdigit()
            and end_idx < len(haystack)
            and (haystack[end_idx].isdigit() or haystack[end_idx] in (".", "%", "‰"))
        ):
            right_ok = False
        if left_ok and right_ok:
            return idx
        pos = idx + 1


def is_quote_grounded(quote: str, chunk_content: str, *, min_chars: int = 2) -> bool:
    """Verify that a citation quote is genuinely grounded in the chunk's verbatim content.

    Defense-in-depth checks:
    1. Normalize benign formatting differences (Markdown bold/code, spaces, fullwidth punct).
    2. Split on ellipses (``...`` / ``……``) and require every non-empty segment to appear as an
       ordered, contiguous substring in ``chunk_content`` without slicing numeric boundaries
       (prevents ``50万元`` matching ``150万元`` and preserves surrounding semantic context).
    3. Require every numeric/percentage token in the quote to exist as a standalone numeric token
       in ``chunk_content``.
    """
    if not quote or not chunk_content:
        return False

    norm_content = normalize_grounding_text(chunk_content)
    if not norm_content:
        return False

    raw_segments = _ELLIPSIS_SPLIT_RE.split(quote.strip())
    segments = [
        normalize_grounding_text(seg).strip(_EDGE_PUNCT)
        for seg in raw_segments
        if seg and seg.strip()
    ]
    segments = [seg for seg in segments if seg]
    if not segments:
        return False

    if sum(len(seg) for seg in segments) < min_chars:
        return False

    cursor = 0
    for seg in segments:
        match_idx = _find_boundary_safe_match(norm_content, seg, start=cursor)
        if match_idx == -1:
            return False
        cursor = match_idx + len(seg)

    # Secondary defense: every numeric/percentage token in the quote must match standalone boundaries.
    for seg in segments:
        for token in _NUM_TOKEN_RE.findall(seg):
            pattern = (
                rf"(?<![\d.]){re.escape(token)}"
                if token.endswith("%")
                else rf"(?<![\d.]){re.escape(token)}(?![\d.%‰])"
            )
            if re.search(pattern, norm_content) is None:
                return False

    return True
