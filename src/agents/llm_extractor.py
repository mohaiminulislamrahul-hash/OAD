"""LLM-based preference extraction (step 2.4).

One structured-output LLM call per user message turns free text into a
``PreferenceUpdate``. The result is then post-processed in code:
platform names are mapped to exact catalog labels (an invalid label would
silently return no products) and unknown platforms are kept as keywords.
If the call fails (quota, network, invalid output), the rule-based extractor
is used instead, so the conversation never breaks.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from src.agents import prompts
from src.agents.components import PreferenceExtractor, RuleBasedPreferenceExtractor
from src.agents.platforms import PLATFORM_LABELS, normalize_platform
from src.agents.schemas import PreferenceUpdate, UserPreferences
from src.utils.llm import parse_structured

logger = logging.getLogger(__name__)

HISTORY_MESSAGES = 6  # recent turns given as context (e.g. answers to our questions)
GAP_FIELDS = ("category", "product_type", "min_price", "max_price", "min_rating")
WITHDRAW_CUES = re.compile(
    r"\b(no|any|anything|without|whatever|remove|forget|drop|regardless|either|"
    r"don'?t care|doesn'?t matter|not important|not needed|instead)\b")


def _history_text(history: Sequence[AnyMessage], latest: str) -> str:
    lines = []
    for message in list(history)[-HISTORY_MESSAGES:]:
        if isinstance(message, HumanMessage) and message.content == latest:
            continue  # the latest message is passed separately
        role = "User" if isinstance(message, HumanMessage) else "Assistant" if isinstance(message, AIMessage) else None
        if role:
            text = message.content if isinstance(message.content, str) else str(message.content)
            lines.append(f"{role}: {text[:500]}")
    return "\n".join(lines) or "(no earlier messages)"


class LLMPreferenceExtractor(PreferenceExtractor):
    def __init__(self, llm: BaseChatModel, fallback: PreferenceExtractor | None = None,
                 method: str = "function_calling"):
        # function_calling is the most widely supported structured-output mode
        # for OpenAI-compatible proxies such as LLMDuckt.
        self.chain = (
            ChatPromptTemplate.from_messages([
                ("system", prompts.PREFERENCE_EXTRACTION_SYSTEM_PROMPT),
                ("human", prompts.PREFERENCE_EXTRACTION_USER_PROMPT),
            ])
            | llm.with_structured_output(PreferenceUpdate, method=method, include_raw=True)
        )
        self.fallback = fallback or RuleBasedPreferenceExtractor()
        self.llm_calls = 0
        self.fallback_calls = 0

    @classmethod
    def from_config(cls) -> "LLMPreferenceExtractor":
        from src.utils.llm import get_llm
        return cls(get_llm())

    def extract(self, message: str, current: UserPreferences,
                history: Sequence[AnyMessage] = ()) -> PreferenceUpdate:
        try:
            self.llm_calls += 1
            update = self.chain.invoke({
                "platforms": ", ".join(PLATFORM_LABELS),
                "current": current.model_dump_json(exclude_defaults=True) or "{}",
                "history": _history_text(history, message),
                "message": message,
            })
            update = self._clean(parse_structured(update, PreferenceUpdate), message, current)
            return self._fill_gaps(update, self.fallback.extract(message, current, history))
        except Exception as error:  # noqa: BLE001 - any LLM failure -> rule-based fallback
            logger.warning("LLM preference extraction failed (%s); using rule-based fallback", error)
            self.fallback_calls += 1
            return self.fallback.extract(message, current, history)

    @staticmethod
    def _fill_gaps(update: PreferenceUpdate, rules: PreferenceUpdate) -> PreferenceUpdate:
        """Key fields the LLM missed but the (free) rule-based extractor found clearly.

        The LLM's values always win; this only guards against an LLM that
        overlooks e.g. "game" or "under 40" (seen with small local models).
        """
        gaps: dict[str, Any] = {name: getattr(rules, name) for name in GAP_FIELDS
                                if getattr(update, name) is None and getattr(rules, name) is not None
                                and name not in update.clear}
        # Known genre/feature words found in the message (e.g. "racing") are kept too.
        for field in ("keywords", "excluded_keywords"):
            have = " ".join(getattr(update, field)).casefold()
            missing = [word for word in getattr(rules, field) if word.casefold() not in have]
            if missing:
                gaps[field] = [*getattr(update, field), *missing]
        try:
            return update.model_copy(update=gaps) if gaps else update
        except ValueError:
            return update

    @staticmethod
    def _clean(update: PreferenceUpdate, message: str = "",
               current: UserPreferences | None = None) -> PreferenceUpdate:
        """Code-side checks of the LLM output (also protects against weaker local models)."""
        changes: dict[str, Any] = {}
        text = message.casefold()
        # Removing preferences needs explicit wording ("no budget", "any platform").
        if update.clear and not WITHDRAW_CUES.search(text):
            changes["clear"] = []
        # "cheaper" without a number is a fixed rule: 30% below the current maximum.
        if current and current.max_price and re.search(r"\bcheaper\b", text) and not re.search(r"\d", text):
            changes["max_price"] = round(current.max_price * 0.7, 2)
        if update.category is not None:
            label = normalize_platform(update.category)
            changes["category"] = label
            if label is None:  # not a catalog platform: keep the wish as search text
                changes["keywords"] = [*update.keywords, update.category]
        for name in ("product_type", "use_case", "brand"):
            value = getattr(update, name)
            if isinstance(value, str) and not value.strip():
                changes[name] = None
        changes["keywords"] = [k.strip() for k in changes.get("keywords", update.keywords) if k.strip()]
        changes["excluded_keywords"] = [k.strip() for k in update.excluded_keywords if k.strip()]
        return update.model_copy(update=changes)


def main() -> None:
    """Manual check against the real LLM: one prompt per message given."""
    import argparse

    from src.agents.schemas import merge_preferences

    parser = argparse.ArgumentParser(description="Try LLM preference extraction (uses LLMDuckt quota)")
    parser.add_argument("messages", nargs="+", help="user messages, processed as consecutive turns")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    extractor = LLMPreferenceExtractor.from_config()
    preferences, history = UserPreferences(), []
    for message in args.messages:
        history.append(HumanMessage(message))
        update = extractor.extract(message, preferences, history)
        preferences = merge_preferences(preferences, update)
        print(f"> {message}\n  update: {update.model_dump(exclude_defaults=True)}"
              f"\n  merged: {preferences.model_dump(exclude_defaults=True)}")
    print(f"LLM calls: {extractor.llm_calls}, fallbacks: {extractor.fallback_calls}")


if __name__ == "__main__":
    main()
