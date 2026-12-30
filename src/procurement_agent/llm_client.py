"""LLM client abstraction and DeepSeek OpenAI-compatible adapter with secret sanitization."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from openai import OpenAI, OpenAIError

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"

# Conservative cache-miss unit prices (CNY per 1M tokens) for deepseek-chat.
DEFAULT_DEEPSEEK_INPUT_PRICE_CNY_PER_M = 2.0
DEFAULT_DEEPSEEK_OUTPUT_PRICE_CNY_PER_M = 3.0

_SECRET_PATTERN = re.compile(r"(sk-[A-Za-z0-9_-]{6,}|Bearer\s+[A-Za-z0-9._-]{8,})")


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """Immutable token accounting record for a single LLM invocation."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.completion_tokens < 0 or self.total_tokens < 0:
            raise ValueError("Token counts must be non-negative.")


@dataclass(frozen=True, slots=True)
class LLMGeneration:
    """Immutable structured generation result pairing raw content with token usage."""

    content: str
    usage: TokenUsage = TokenUsage()


def estimate_cost_cny(
    usage: TokenUsage,
    *,
    input_price_per_million: float = DEFAULT_DEEPSEEK_INPUT_PRICE_CNY_PER_M,
    output_price_per_million: float = DEFAULT_DEEPSEEK_OUTPUT_PRICE_CNY_PER_M,
) -> float:
    """Estimate single-call LLM cost in CNY using configurable per-million-token prices."""
    if input_price_per_million < 0 or output_price_per_million < 0:
        raise ValueError("Token unit prices must be non-negative.")
    input_cost = (usage.prompt_tokens / 1_000_000) * input_price_per_million
    output_cost = (usage.completion_tokens / 1_000_000) * output_price_per_million
    return round(input_cost + output_cost, 6)


class LLMError(RuntimeError):
    """Sanitized upstream LLM invocation error."""


def sanitize_secret_text(text: str) -> str:
    """Redact API keys or Bearer tokens before logging or returning error messages."""
    return _SECRET_PATTERN.sub("[REDACTED_SECRET]", text)


@runtime_checkable
class LLMClient(Protocol):
    """Minimal JSON-generation contract decoupled from concrete LLM SDKs."""

    @property
    def model_name(self) -> str: ...

    def generate_json(self, system_prompt: str, user_prompt: str) -> str: ...


class DeepSeekClient:
    """DeepSeek adapter using OpenAI SDK (json_object mode, max_retries=0)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        timeout: float = 30.0,
    ) -> None:
        resolved_key = (api_key or os.environ.get("DEEPSEEK_API_KEY") or "").strip()
        if not resolved_key:
            raise ValueError("DEEPSEEK_API_KEY is required to initialize DeepSeekClient.")
        resolved_base = (
            base_url or os.environ.get("DEEPSEEK_BASE_URL") or DEFAULT_DEEPSEEK_BASE_URL
        ).strip()
        self._model = model
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base,
            timeout=timeout,
            max_retries=0,
        )

    @property
    def model_name(self) -> str:
        return self._model

    def generate_json_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMGeneration:
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
                temperature=0.0,
            )
        except OpenAIError as exc:
            raise LLMError(
                f"DeepSeek API request failed: {sanitize_secret_text(str(exc))}"
            ) from None

        content = completion.choices[0].message.content if completion.choices else None
        if not content or not content.strip():
            raise LLMError("DeepSeek API returned empty message content.")

        raw_usage = getattr(completion, "usage", None)
        if raw_usage is None:
            usage = TokenUsage()
        else:
            prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)
            total_tokens = int(
                getattr(raw_usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
            )
            usage = TokenUsage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
        return LLMGeneration(content=content, usage=usage)

    def generate_json(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate_json_with_usage(system_prompt, user_prompt).content
