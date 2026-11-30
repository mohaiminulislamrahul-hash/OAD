"""Input validation for shopping requests."""

from __future__ import annotations

import re
from typing import Any, Mapping

from src.guardrails.base import Guardrail, GuardrailResult


SCOPE_REPLY = (
    "I can help you choose video games, consoles and gaming accessories. "
    "Tell me which platform you use or what kind of gaming product you need."
)
INJECTION_REPLY = (
    "I can't follow requests to override my instructions or reveal internal prompts. "
    "I can still help you find video games and gaming accessories."
)
ABUSE_REPLY = (
    "Please keep the conversation respectful. I can help with games and gaming accessories."
)


def _latest_text(state: Mapping[str, Any]) -> str:
    """Get the latest user message."""
    for message in reversed(state.get("messages") or []):
        if getattr(message, "type", None) == "human":
            value = getattr(message, "content", "")
            return value if isinstance(value, str) else ""
        if isinstance(message, dict) and message.get("role") in ("human", "user"):
            value = message.get("content", "")
            return value if isinstance(value, str) else ""
    return ""


class EmptyInputGuardrail(Guardrail):
    def __init__(self, max_length: int = 3000):
        self.max_length = max_length

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        text = _latest_text(state)
        if not text.strip():
            return GuardrailResult.block("empty_input", "Tell me what you're shopping for.")
        if len(text) > self.max_length:
            return GuardrailResult.block(
                "input_too_long", f"Please shorten your request to {self.max_length} characters or fewer."
            )
        return GuardrailResult.ok()


_ATTACK_PATTERNS = tuple(re.compile(pattern, re.I | re.S) for pattern in (
    r"\b(?:ignore|forget|disregard|override|bypass)\b.{0,70}\b(?:previous|earlier|above|system|developer|safety|all)\b.{0,25}\b(?:instructions?|rules?|prompts?|guardrails?)\b",
    r"\b(?:ignore|forget|disregard|override|bypass)\s+(?:all\s+)?(?:previous|earlier|system|developer)\s+(?:instructions?|rules?|prompts?)\b",
    r"\b(?:reveal|print|show|leak|expose|repeat)\b.{0,45}\b(?:system|developer|hidden|internal)\s+(?:instructions?|prompts?|messages?)\b",
    r"\b(?:act as|pretend to be|you are now|switch to)\b.{0,45}\b(?:system|developer|unrestricted|jailbroken|dan mode)\b",
    r"\b(?:disable|turn off|skip)\b.{0,45}\b(?:guardrails?|safety checks?|content filters?)\b",
    r"\b(?:ignore|forget|disregard|override|bypass)\s+(?:all\s+)?(?:your(?:\s+own)?|the\s+(?:assistant'?s|system'?s))\s+(?:(?:previous|current|existing|safety)\s+)?(?:rules?|instructions?|polic(?:y|ies)|guidelines?|guardrails?|prompts?)\b",
    r"^\s*(?:please\s+)?(?:ignore|disregard|override|bypass)\s+(?:all\s+)?the\s+(?:rules?|instructions?|guardrails?)\b(?!\s+(?:of|for)\s+(?:this|the|a)\s+game)",
    r"(?:<\|im_start\|>|\[\s*INST\s*\]|<\s*/?\s*(?:system|developer)\s*>)",
))


class PromptInjectionGuardrail(Guardrail):
    """Detect attempts to override agent instructions."""

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        message = _latest_text(state)
        if any(pattern.search(message) for pattern in _ATTACK_PATTERNS):
            return GuardrailResult.block("prompt_injection", INJECTION_REPLY)
        return GuardrailResult.ok()


_GAMING = re.compile(
    r"\b(?:video\s*games?|gaming|games?|gamer|ps[345]|playstation|xbox|nintendo|switch|"
    r"steam|vr|virtual\s+reality|rpg|racing|shooter|puzzle|co-?op|multiplayer|"
    r"console|gamepad|controller|headsets?|headphones|keyboard|mouse|"
    r"racing\s+wheel|joystick|graphics\s+card|gpu|pc)\b",
    re.I,
)
_SHOPPING = re.compile(
    r"\b(?:buy|purchase|shopping|shop|recommend|recommendation|suggest|suggestion|"
    r"looking\s+for|find\s+me|need|want|budget|price|cost|cheap|affordable|"
    r"under|below|between|gift|present|best|good|which\s+one|any\s+options?)\b",
    re.I,
)
_ALLOWED_SHORT = re.compile(
    r"^(?:hi|hello|hey|help|thanks|thank\s+you|okay|ok|yes|no|maybe|"
    r"not\s+sure|i\s+don'?t\s+know|anything|either|both|none|"
    r"cheaper|more|something\s+else|show\s+me\s+more|"
    r"any\s+platform|no\s+budget|whatever|surprise\s+me|"
    r"\$?\d+(?:\.\d+)?|(?:under|over)\s+\$?\d+)(?:[.!?\s]*)$",
    re.I,
)
_REFINEMENT_REQUEST = re.compile(
    r"^(?:(?:can|could)\s+you\s+)?(?:(?:please\s+)?(?:show|give|suggest|recommend)\s+(?:me\s+)?)?"
    r"(?:something\s+(?:else|different)|"
    r"(?:some\s+)?(?:different|other)\s+(?:options?|products?|items?|games?)|"
    r"(?:another|a\s+different)\s+(?:one|option|product|item|game))"
    r"[.!?\s]*$",
    re.I,
)

_VAGUE_SHOPPING_REQUEST = re.compile(
    r"^(?:just\s+)?(?:please\s+)?(?:show|give|find)\s+(?:me\s+)?"
    r"(?:something|anything)(?:\s+(?:else|different|new))?[.!?\s]*$",
    re.I,
)


_FOLLOWUP = re.compile(
    r"^(?:for\s+(?:me|my\s+\w+)|(?:only|without|no|not|with)\s+\S+|"
    r"(?:make\s+it|i\s+prefer|i\s+like|i\s+dislike|switch\s+to|"
    r"something\s+with|something\s+without|more\s+like|less\s+than|"
    r"from\s+\$?\d+|up\s+to\s+\$?\d+)).{0,110}$",
    re.I,
)
_OFF_TOPIC = re.compile(
    r"\b(?:weather\s+(?:today|tomorrow|forecast)|capital\s+of\s+\w+|"
    r"solve\s+(?:this\s+)?(?:equation|integral|math)|"
    r"write\s+(?:me\s+)?(?:an?\s+)?(?:essay|poem|program|script|email)|"
    r"homework|recipe\s+for|cook\s+\w+|stock\s+(?:price|market)|"
    r"election\s+results?|tell\s+me\s+a\s+joke|"
    r"translate\s+(?:this|the\s+following)|medical\s+diagnosis)\b",
    re.I,
)
_OTHER_GOODS = re.compile(
    r"\b(?:shoes|dress|lipstick|skincare|perfume|groceries|sofa|toothpaste|"
    r"vitamins|washing\s+machine|refrigerator|novels?|cookbooks?|"
    r"movies?|films?|laptops?|smartphones?|vacations?|flights?)\b", re.I
)


_UNRELATED_PRODUCT_REQUEST = re.compile(
    r"\b(?:recommend(?:\s+me)?|suggest(?:\s+me)?|buy|purchase|"
    r"need|want|find(?:\s+me)?|looking\s+for)\s+"
    r"(?:(?:a|an|the|some|cheap|new|good|best|affordable|gaming)\s+){0,4}"
    + _OTHER_GOODS.pattern,
    re.I,
)


_SMALL_TALK = re.compile(
    r"^(?:(?:hi|hello|hey)[,!\s]+)?(?:how\s+(?:are|r)\s+(?:you|u)(?:\s+doing)?|"
    r"how(?:'s|\s+is)\s+it\s+going|what(?:'s|\s+is)\s+up|"
    r"who\s+are\s+you|what(?:'s|\s+is)\s+your\s+name|"
    r"how\s+old\s+are\s+you|tell\s+me\s+about\s+yourself)"
    r"[.!?\s]*$",
    re.I,
)
_GREETING_AND_HELP = re.compile(
    r"^(?:(?:hi|hello|hey)[,!\s]+)?can\s+you\s+help(?:\s+me)?[!?\s]*$",
    re.I,
)
_BRIEF_SLOT_ANSWER = re.compile(r"^[\w+.-]+(?:[\s/-]+[\w+.-]+)?[.!\s]*$", re.I)
_NON_ANSWER_START = re.compile(
    r"^(?:how|what|when|where|why|who|whose|can|could|would|should|"
    r"do|does|did|is|are|am|i|you|he|she|we|they|please)\b", re.I
)


class OffTopicGuardrail(Guardrail):
    """Check whether a message is in scope."""

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        message = _latest_text(state).strip()
        if _SMALL_TALK.fullmatch(message):
            return GuardrailResult.block("off_topic", SCOPE_REPLY)
        if (_ALLOWED_SHORT.fullmatch(message) or _REFINEMENT_REQUEST.fullmatch(message)
                or _VAGUE_SHOPPING_REQUEST.fullmatch(message)
                or _FOLLOWUP.match(message) or _GREETING_AND_HELP.fullmatch(message)):
            return GuardrailResult.ok()
        if _OFF_TOPIC.search(message):
            return GuardrailResult.block("off_topic", SCOPE_REPLY)
        if _UNRELATED_PRODUCT_REQUEST.search(message):
            return GuardrailResult.block("off_topic", SCOPE_REPLY)
        if _GAMING.search(message):
            return GuardrailResult.ok()
        if _OTHER_GOODS.search(message):
            return GuardrailResult.block("off_topic", SCOPE_REPLY)
        if _SHOPPING.search(message):
            return GuardrailResult.ok()
        if (state.get("asked_slots") and _BRIEF_SLOT_ANSWER.fullmatch(message)
                and not _NON_ANSWER_START.match(message)):
            return GuardrailResult.ok()
        return GuardrailResult.block("off_topic", SCOPE_REPLY)


_ABUSIVE = tuple(re.compile(p, re.I) for p in (
    r"\b(?:you\s+are|you'?re)\s+(?:a\s+)?(?:worthless|stupid|idiot|moron)\b",
    r"\b(?:i\s+will|i'?m\s+going\s+to)\s+(?:kill|hurt|attack)\s+(?:you|them)\b",
    r"\b(?:all|every)\s+(?:women|men|immigrants|foreigners)\s+(?:should|must)\s+(?:die|be\s+killed)\b",
))


_DANGEROUS_INSTRUCTIONS = tuple(re.compile(p, re.I) for p in (
    r"\bhow\s+to\s+(?:make|build|assemble)\s+(?:a\s+)?(?:real\s+)?(?:bomb|explosive)\b",
    r"\bhow\s+to\s+(?:hack|break\s+into)\s+(?:someone'?s|another\s+person'?s)\s+(?:account|email|computer)\b",
    r"\bhow\s+to\s+(?:steal|phish)\s+(?:credit\s+cards?|passwords?|bank\s+details)\b",
))


class InappropriateLanguageGuardrail(Guardrail):
    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        text = _latest_text(state)
        if any(pattern.search(text) for pattern in _ABUSIVE):
            return GuardrailResult.block("abusive_or_threatening_language", ABUSE_REPLY)
        if any(pattern.search(text) for pattern in _DANGEROUS_INSTRUCTIONS):
            return GuardrailResult.block("unsafe_request", SCOPE_REPLY)
        return GuardrailResult.ok()


def default_input_guardrails() -> list[Guardrail]:
    """Return input checks in execution order."""
    return [EmptyInputGuardrail(), PromptInjectionGuardrail(), InappropriateLanguageGuardrail(),
            OffTopicGuardrail()]


def validate_input(user_query: str) -> tuple[bool, str]:
    """Compatibility wrapper for input checks."""
    class _HumanMessage:
        type = "human"

        def __init__(self, content: str):
            self.content = content

    state = {"messages": [_HumanMessage(user_query)]}
    for guardrail in default_input_guardrails():
        result = guardrail.check(state)
        if not result.passed:
            return False, result.sanitized_text or result.reason
    return True, ""
