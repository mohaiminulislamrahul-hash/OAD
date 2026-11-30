"""Chat model factory: LLMDuckt (OpenAI-compatible API) or a local Ollama model.

Both are reached through LangChain's ``ChatOpenAI`` because Ollama offers an
OpenAI-compatible endpoint, so the rest of the system does not know which
provider is used. Select it with ``LLM_PROVIDER`` in ``.env``.
"""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from src.utils import config


class LLMNotConfiguredError(RuntimeError):
    """Raised when the selected provider is not usable (e.g. no API key)."""


def get_llm(model: str | None = None, timeout: float | None = None, max_retries: int = 1) -> BaseChatModel:
    """Return the chat model configured in ``.env``.

    LLMDuckt: every ``invoke`` counts against the quota (1,000 prompts per
    student per month), so retries are kept low. Ollama: local, no quota,
    but slower; the timeout is longer.
    """
    from langchain_openai import ChatOpenAI

    if config.LLM_PROVIDER == "ollama":
        effort = config.OLLAMA_REASONING_EFFORT
        return ChatOpenAI(
            model=model or config.OLLAMA_MODEL,
            api_key="ollama",  # required by the client, ignored by Ollama
            base_url=config.OLLAMA_BASE_URL,
            timeout=timeout or 120.0,
            max_retries=max_retries,
            **({"reasoning_effort": effort} if effort else {}),
        )
    if config.LLM_PROVIDER != "llmduckt":
        raise LLMNotConfiguredError(f"Unknown LLM_PROVIDER {config.LLM_PROVIDER!r} (use llmduckt or ollama)")
    if not config.LLMDUCKT_API_KEY or config.LLMDUCKT_API_KEY.startswith("YOUR-"):
        raise LLMNotConfiguredError("Set LLMDUCKT_API_KEY in .env (see .env.example)")
    effort = config.LLM_REASONING_EFFORT
    return ChatOpenAI(
        model=model or config.LLM_MODEL_NAME,
        api_key=config.LLMDUCKT_API_KEY,
        base_url=config.LLMDUCKT_BASE_URL,
        timeout=timeout or 30.0,
        max_retries=max_retries,
        **({"reasoning_effort": effort} if effort else {}),
    )


_NULL_STRINGS = {"none", "null", "nil", "n/a", ""}


def parse_structured(result: Any, schema: type[BaseModel]) -> BaseModel:
    """Validate the output of ``with_structured_output(..., include_raw=True)``.

    Smaller local models sometimes write ``"None"``/``"null"`` as strings,
    which fails validation. In that case the raw tool-call arguments are
    cleaned (null strings -> None, None lists -> []) and validated again.
    Also accepts an already parsed object or a plain dict.
    """
    if isinstance(result, schema):
        return result
    if isinstance(result, dict) and {"raw", "parsed"} <= result.keys():
        if isinstance(result["parsed"], schema):
            return result["parsed"]
        tool_calls = getattr(result["raw"], "tool_calls", None) or []
        if not tool_calls:
            raise ValueError(f"No structured output: {result.get('parsing_error')}")
        result = tool_calls[0]["args"]
    cleaned = {}
    for key, value in dict(result).items():
        if isinstance(value, str) and value.strip().casefold() in _NULL_STRINGS:
            value = None
        field = schema.model_fields.get(key)
        if value is None and field is not None and field.default_factory is list:
            value = []
        cleaned[key] = value
    return schema.model_validate(cleaned)
