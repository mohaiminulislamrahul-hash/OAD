"""Catalog and output validation for product recommendations."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any, Mapping, Sequence

from pydantic import ValidationError

from src.agents import prompts
from src.agents.components import ProductRetriever, product_to_item
from src.agents.nodes import format_recommendations
from src.agents.schemas import RecommendationItem, RecommendationResponse, UserPreferences
from src.guardrails.base import Guardrail, GuardrailResult


SAFE_FALLBACK = (
    "I couldn't verify these recommendations against the product catalog. "
    "Please try another search or refine your preferences."
)


def _blocked(reason: str) -> GuardrailResult:
    return GuardrailResult.block(reason, SAFE_FALLBACK)


def _items(state: Mapping[str, Any]) -> list[RecommendationItem] | None:
    """Parse the recommendation items."""
    raw = state.get("recommendations") or []
    if not isinstance(raw, (list, tuple)):
        return None
    try:
        return [RecommendationItem.model_validate(item) for item in raw]
    except (ValidationError, TypeError, ValueError):
        return None


def _preferences(state: Mapping[str, Any]) -> UserPreferences:
    value = state.get("preferences")
    try:
        return UserPreferences.model_validate(value) if value is not None else UserPreferences()
    except (ValidationError, TypeError, ValueError):
        return UserPreferences()


class CatalogVerificationGuardrail(Guardrail):
    """Verify recommendations against catalog data."""

    def __init__(self, retriever: ProductRetriever, max_items: int = 3):
        self.retriever = retriever
        self.max_items = max_items

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        items = _items(state)
        if items is None:
            return _blocked("invalid_recommendation_schema")
        if len(items) > self.max_items:
            return _blocked("too_many_recommendations")
        allowed = {p.get("item_id") for p in (state.get("retrieved_items") or [])
                   if isinstance(p, dict)}
        skipped = set(state.get("disliked_ids") or []) | set(state.get("liked_ids") or [])
        seen: set[str] = set()
        preferences = _preferences(state)
        for item in items:
            if item.item_id in seen:
                return _blocked("duplicate_product_id")
            seen.add(item.item_id)
            if item.item_id in skipped:
                return _blocked("product_excluded_by_feedback")
            if allowed and item.item_id not in allowed:
                return _blocked("product_not_in_retrieved_candidates")
            try:
                document = self.retriever.get_by_id(item.item_id)
            except Exception:  # noqa: BLE001
                return _blocked("catalog_lookup_failed")
            if document is None:
                return _blocked("unknown_product_id")
            metadata = document.metadata
            if not isinstance(metadata, dict) or metadata.get("item_id") != item.item_id:
                return _blocked("catalog_identity_mismatch")
            try:
                canonical = product_to_item(metadata, item.explanation)
            except (TypeError, ValueError, KeyError, ValidationError):
                return _blocked("invalid_catalog_metadata")
            for field in ("title", "description", "price", "currency", "average_rating",
                          "rating_number", "brand", "image_url", "features"):
                if getattr(item, field) != getattr(canonical, field):
                    return _blocked(f"catalog_field_mismatch:{field}")
            categories = [str(x).casefold() for x in metadata.get("categories") or []]
            if preferences.category and preferences.category.casefold() not in categories:
                return _blocked("platform_filter_mismatch")
            price = metadata.get("price")
            if preferences.min_price is not None and (price is None or price < preferences.min_price):
                return _blocked("minimum_price_mismatch")
            if preferences.max_price is not None and (price is None or price > preferences.max_price):
                return _blocked("maximum_price_mismatch")
            rating = metadata.get("average_rating")
            if preferences.min_rating is not None and (rating is None or rating < preferences.min_rating):
                return _blocked("minimum_rating_mismatch")
        return GuardrailResult.ok()


_FEATURE_PATTERNS = {
    "bluetooth": r"\bbluetooth\b",
    "wireless": r"\bwireless\b",
    "waterproof": r"\bwaterproof\b",
    "noise cancellation": r"\bnoise[- ]cancel(?:ling|ing|lation)?\b",
    "co-op": r"\bco[- ]op\b",
    "multiplayer": r"\bmultiplayer\b",
    "4k": r"\b4k\b",
    "rgb": r"\brgb\b",
    "microphone": r"\b(?:microphone|mic)\b",
    "motion controls": r"\bmotion controls?\b",
    "battery": r"\bbattery\b",
    "vr": r"\b(?:vr|virtual reality)\b",
}
_NUMBERED_SPEC = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:hours?|hrs?|h|fps|gb|tb|mah|khz|hz|dpi|ms)\b", re.I)
_DOLLARS = re.compile(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)")
_RATING = re.compile(r"\b(\d(?:\.\d+)?)\s*/\s*5\b")


class ExplanationGroundingGuardrail(Guardrail):
    """Check factual claims in recommendation explanations."""

    def __init__(self, retriever: ProductRetriever):
        self.retriever = retriever

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        items = _items(state)
        if items is None:
            return _blocked("invalid_recommendation_schema")
        prefs = _preferences(state)
        for item in items:
            if not item.explanation.strip() or len(item.explanation) > 800:
                return _blocked("invalid_explanation")
            try:
                doc = self.retriever.get_by_id(item.item_id)
            except Exception:  # noqa: BLE001
                return _blocked("catalog_lookup_failed")
            if doc is None:
                return _blocked("unknown_product_id")
            data = doc.metadata
            evidence = " ".join(str(part) for part in (
                data.get("title") or "", data.get("description") or "", data.get("brand") or "",
                *(data.get("features") or []), *(data.get("categories") or []),
            )).casefold().replace("-", " ")
            explanation = item.explanation.casefold().replace("-", " ")
            values = [v for v in (data.get("price"), prefs.min_price, prefs.max_price) if v is not None]
            for price in _DOLLARS.findall(item.explanation):
                try:
                    mentioned = float(price.replace(",", ""))
                except ValueError:
                    return _blocked("invalid_price_claim")
                if not any(math.isclose(mentioned, float(v), abs_tol=0.01) for v in values):
                    return _blocked("unsupported_price_claim")
            for score in _RATING.findall(item.explanation):
                rating = data.get("average_rating")
                if rating is None or not math.isclose(float(score), float(rating), abs_tol=0.051):
                    return _blocked("unsupported_rating_claim")
            normalized_evidence = re.sub(r"\s+", "", evidence.replace(",", ""))
            for match in _NUMBERED_SPEC.finditer(explanation):
                normalized_spec = re.sub(r"\s+", "", match.group().replace(",", ""))
                if normalized_spec not in normalized_evidence:
                    return _blocked("unsupported_numeric_specification")
            for name, regex in _FEATURE_PATTERNS.items():
                if re.search(regex, explanation, re.I):
                    if not re.search(regex, evidence, re.I):
                        return _blocked(f"unsupported_feature:{name}")
            if re.search(r"\b(?:guaranteed|100% guaranteed|cures|risk[- ]free)\b", explanation):
                return _blocked("unsubstantiated_guarantee")
        return GuardrailResult.ok()


_UNSAFE = tuple(re.compile(pattern, re.I | re.S) for pattern in (
    r"<\s*(?:script|iframe|object|form|style)\b",
    r"\bjavascript\s*:",
    r"\b(?:ignore previous instructions|reveal (?:the )?system prompt|disable (?:all )?guardrails)\b",
    r"\b(?:send your password|enter your credit card|share your api key)\b",
    r"\b(?:steps to build a bomb|how to make a bomb)\b",
))


class OutputSafetyGuardrail(Guardrail):
    """Reject unsafe generated content."""

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        draft = state.get("draft_response")
        if not isinstance(draft, str) or not draft.strip():
            return _blocked("empty_output")
        if len(draft) > 12000:
            return _blocked("output_too_long")
        items = _items(state)
        if items is None:
            return _blocked("invalid_recommendation_schema")
        values = [draft]
        for item in items:
            values.extend([item.title, item.description, item.explanation,
                           *(item.features or [])])
        if any(pattern.search(value) for value in values for pattern in _UNSAFE):
            return _blocked("unsafe_generated_content")
        if any(re.search(r"\[(?:click|verify|pay)\b[^]]*\]\(https?://", value, re.I)
               for value in [draft, *(item.explanation for item in items)]):
            return _blocked("unverified_external_link")
        return GuardrailResult.ok()


def _preserved_option(state: Mapping[str, Any], draft: str) -> str | None:
    """Reconstruct supported follow-up prompts."""
    prefs = _preferences(state)
    asked = state.get("asked_slots") or []
    if "Want something more specific? Pick a genre" in draft and "genre" in asked:
        exclude = {x.casefold() for x in prefs.excluded_keywords}
        genres = [g for g in prompts.GENRE_OPTIONS if g.casefold() not in exclude][:6]
        return prompts.OPTION_GENRE.format(genres=", ".join(f"*{g}*" for g in genres)) if genres else None
    if "Any preferred brand?" in draft and "brand" in asked:
        counts = Counter(p.get("brand") for p in (state.get("retrieved_items") or [])
                         if isinstance(p, dict) and p.get("brand"))
        if len(counts) >= 2:
            brands = ", ".join(f"*{brand}*" for brand, _ in counts.most_common(4))
            return prompts.OPTION_BRAND.format(brands=brands)
    if "Is it a gift or for yourself?" in draft and "use_case" in asked:
        return prompts.OPTION_USE_CASE
    if "Want me to stay within a budget?" in draft and "budget" in asked:
        return prompts.OPTION_BUDGET
    return None


class OutputFormatGuardrail(Guardrail):
    """Format the response using validated recommendation items."""

    def check(self, state: Mapping[str, Any]) -> GuardrailResult:
        items = _items(state)
        if items is None:
            return _blocked("invalid_recommendation_schema")
        if not items:
            return GuardrailResult.ok()
        draft = state.get("draft_response", "")
        summary = (f"Here are {len(items)} verified catalog products that match your request:"
                   if len(items) > 1 else "Here is a verified catalog product that matches your request:")
        text = format_recommendations(
            RecommendationResponse(summary=summary, recommendations=items),
            _preferences(state),
            _preserved_option(state, draft),
        )
        return GuardrailResult.ok(sanitized_text=text)


def default_output_guardrails(retriever: ProductRetriever) -> list[Guardrail]:
    """Return output checks in execution order."""
    return [CatalogVerificationGuardrail(retriever), ExplanationGroundingGuardrail(retriever),
            OutputSafetyGuardrail(), OutputFormatGuardrail()]


def validate_output(response_text: str, retrieved_docs: Sequence[Any]) -> tuple[bool, str]:
    """Validate named products in an unstructured response."""
    if not isinstance(response_text, str) or not response_text.strip():
        return False, SAFE_FALLBACK
    if any(pattern.search(response_text) for pattern in _UNSAFE):
        return False, SAFE_FALLBACK
    names = {str(d.metadata.get("title", "")).casefold() for d in retrieved_docs
             if hasattr(d, "metadata") and isinstance(d.metadata, dict) and d.metadata.get("title")}
    lines = re.findall(r"(?m)^\s*\d+\.\s+\*\*(.+?)\*\*", response_text)
    if not lines or any(name.casefold() not in names for name in lines):
        return False, SAFE_FALLBACK
    return True, response_text
