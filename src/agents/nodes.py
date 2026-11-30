"""Graph nodes of the single-agent recommender.

All nodes are methods of ``AgentNodes``. Its dependencies (retriever,
preference extractor, recommender, guardrails) are injected in the
constructor, so tests and the real application only differ in what they pass
to ``create_agent`` (dependency injection). Each node reads the state and
returns only the fields it changes; LangGraph merges them into the state.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from pydantic import ValidationError

from src.agents import prompts
from src.agents.components import PreferenceExtractor, ProductRetriever, Recommender
from src.agents.schemas import (
    Feedback,
    RecommendationItem,
    RecommendationResponse,
    UserPreferences,
    merge_preferences,
)
from src.agents.state import AgentState, Slot
from src.guardrails.base import Guardrail, GuardrailResult

MAX_CLARIFICATIONS = 2  # after this many questions we recommend anyway
FETCH_K = 50  # max candidates fetched before filtering; the best k go to the recommender


# --------------------------------------------------------------------------
# Pure helper functions (no side effects, easy to unit test)
# --------------------------------------------------------------------------

def latest_user_text(messages: Sequence[AnyMessage]) -> str:
    for message in reversed(messages or []):
        if isinstance(message, HumanMessage):
            return message.text if isinstance(message.text, str) else str(message.content)
    return ""


def missing_slot(preferences: UserPreferences, asked: Sequence[str]) -> Slot | None:
    """The most important unknown preference we have not asked about yet.

    A request is specific enough once we know *what* (product type or concrete
    wishes like "racing") and *for which platform*. Budget, rating and brand
    are optional and only offered as options.
    """
    if not preferences.product_type and not preferences.keywords and "product_type" not in asked:
        return "product_type"
    if not preferences.category and "category" not in asked:
        return "category"
    return None


# Catalog category labels that say what kind of product an item is.
HARDWARE_LABELS = {"accessories", "consoles", "microconsoles", "standalone hardware",
                   "handheld game systems", "playstation vr hardware"}
# Words that make a product type hardware even if it contains "game" ("game console").
HARDWARE_WORDS = {"console", "consoles", "system", "controller", "controllers", "accessory",
                  "accessories", "headset", "keyboard", "mouse", "wheel", "charger", "case",
                  "stand", "card", "cable", "adapter", "grip", "skin", "dock"}


def product_kind(categories: Sequence[str]) -> str | None:
    """'game' / 'hardware' according to the catalog labels, None if unlabelled.

    The catalog marks items as games ("Games", "Value Games Under $20", ...)
    or hardware ("Accessories", "Consoles"); >83% of products per platform
    carry such a label (VR is the exception).
    """
    labels = [c.casefold() for c in categories if c.casefold() != "video games"]
    is_game = any("games" in label.split() for label in labels)
    is_hardware = any(label in HARDWARE_LABELS for label in labels)
    if is_game == is_hardware:
        return None
    return "game" if is_game else "hardware"


def wanted_kind(product_type: str | None) -> str | None:
    """'game' for "game", "racing game", "board games"; 'hardware' for anything else."""
    if not product_type or not product_type.strip():
        return None
    words = set(re.findall(r"[a-z]+", product_type.casefold()))
    return "game" if words & {"game", "games"} and not words & HARDWARE_WORDS else "hardware"


def type_conflict(product_type: str | None, categories: Sequence[str]) -> bool:
    """True if the catalog labels contradict the wanted product type.

    Similarity search alone mixes games and accessories (e.g. "game for my
    kid" also finds "accessory kit for kids"; on Switch 80% of the products
    are accessories). Unlabelled items are kept.
    """
    wanted, kind = wanted_kind(product_type), product_kind(categories)
    return wanted is not None and kind is not None and wanted != kind


def describe_constraints(preferences: UserPreferences) -> str:
    parts = []
    if preferences.category:
        parts.append(preferences.category)
    if query := preferences.search_query():
        parts.append(query)
    if preferences.min_price is not None and preferences.max_price is not None:
        parts.append(f"${preferences.min_price:.0f}-${preferences.max_price:.0f}")
    elif preferences.max_price is not None:
        parts.append(f"under ${preferences.max_price:.0f}")
    elif preferences.min_price is not None:
        parts.append(f"over ${preferences.min_price:.0f}")
    if preferences.min_rating is not None:
        parts.append(f"rated {preferences.min_rating:g}+")
    if preferences.excluded_keywords:
        parts.append("no " + ", ".join(preferences.excluded_keywords))
    return ", ".join(parts) or "no constraints yet"


def proactive_option(preferences: UserPreferences, products: Sequence[dict[str, Any]],
                     offered: Sequence[str]) -> tuple[str, str] | None:
    """The most useful not-yet-offered option for a broad request: (slot, text).

    Offered after a recommendation instead of asking another question, so the
    user gets results immediately and can narrow them down in one step.
    Brand suggestions come from the retrieved products (catalog-grounded).
    """
    kind = wanted_kind(preferences.product_type)
    excluded = {k.casefold() for k in preferences.excluded_keywords}
    if kind == "game" and not preferences.keywords and "genre" not in offered:
        genres = [g for g in prompts.GENRE_OPTIONS if g.casefold() not in excluded]
        return "genre", prompts.OPTION_GENRE.format(genres=", ".join(f"*{g}*" for g in genres[:6]))
    if kind == "hardware" and not preferences.brand and "brand" not in offered:
        counts = Counter(p.get("brand") for p in products if p.get("brand"))
        if len(counts) >= 2:
            brands = ", ".join(f"*{b}*" for b, _ in counts.most_common(4))
            return "brand", prompts.OPTION_BRAND.format(brands=brands)
    if not preferences.use_case and "use_case" not in offered:
        return "use_case", prompts.OPTION_USE_CASE
    if preferences.min_price is None and preferences.max_price is None and "budget" not in offered:
        return "budget", prompts.OPTION_BUDGET
    return None


def format_recommendations(response: RecommendationResponse, preferences: UserPreferences,
                           option: str | None = None) -> str:
    lines = [response.summary, f"_Based on: {describe_constraints(preferences)}_", ""]
    for number, item in enumerate(response.recommendations, 1):
        details = []
        if item.price is not None:
            details.append(f"${item.price:.2f}")
        if item.average_rating is not None:
            votes = (f" ({item.rating_number:,} rating{'s' if item.rating_number != 1 else ''})"
                     if item.rating_number else "")
            details.append(f"{item.average_rating:.1f}/5{votes}")
        if item.brand:
            details.append(f"by {item.brand}")
        suffix = f" - {' · '.join(details)}" if details else ""
        lines.append(f"{number}. **{_shorten(item.title, 90)}**{suffix}")
        if summary := _shorten(item.description or "; ".join(item.features), 160):
            lines.append(f"   {summary}")
        lines.append(f"   *Why:* {item.explanation}")
    lines += ["", option, prompts.REFINE_HINT] if option else ["", prompts.REFINE_HINT]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Nodes
# --------------------------------------------------------------------------

class AgentNodes:
    def __init__(self, retriever: ProductRetriever, extractor: PreferenceExtractor,
                 recommender: Recommender, input_guardrails: Sequence[Guardrail],
                 output_guardrails: Sequence[Guardrail], k: int = 8):
        self.retriever = retriever
        self.extractor = extractor
        self.recommender = recommender
        self.input_guardrails = list(input_guardrails)
        self.output_guardrails = list(output_guardrails)
        self.k = k

    # ---- feedback (button clicks, no LLM) --------------------------------

    def apply_feedback(self, state: AgentState) -> dict[str, Any]:
        liked = list(state.get("liked_ids", []))
        disliked = list(state.get("disliked_ids", []))
        recommendations = list(state.get("recommendations", []))
        try:
            feedback = Feedback.model_validate(state.get("feedback"))
        except ValidationError:
            return {"feedback": None, "messages": [AIMessage("Sorry, I couldn't read that feedback.")]}

        product = self.retriever.get_by_id(feedback.item_id)
        if product is None:
            reply = "I couldn't find that product in the catalog."
        elif feedback.action == "like":
            liked = _add(liked, feedback.item_id)
            disliked = [i for i in disliked if i != feedback.item_id]
            reply = (f"Great, noted that you like **{_shorten(product.metadata['title'], 70)}**. "
                     "I'll keep that in mind - ask for something similar any time.")
        else:
            disliked = _add(disliked, feedback.item_id)
            liked = [i for i in liked if i != feedback.item_id]
            recommendations = [r for r in recommendations if r.item_id != feedback.item_id]
            reply = (f"Got it, I won't suggest **{_shorten(product.metadata['title'], 70)}** again. "
                     "Tell me what didn't fit (price, platform, genre...) and I'll refine.")
        return {"feedback": None, "liked_ids": liked, "disliked_ids": disliked,
                "recommendations": recommendations, "messages": [AIMessage(reply)]}

    # ---- guardrail hooks --------------------------------------------------

    def input_guardrail(self, state: AgentState) -> dict[str, Any]:
        for guardrail in self.input_guardrails:
            result = guardrail.check(state)
            if not result.passed:
                return {"guardrail_result": result}
        return {"guardrail_result": None}

    def refuse(self, state: AgentState) -> dict[str, Any]:
        result = state.get("guardrail_result") or GuardrailResult.block("blocked")
        return {"messages": [AIMessage(result.sanitized_text or prompts.DEFAULT_REFUSAL)],
                "draft_response": "", "recommendations": []}

    def output_guardrail(self, state: AgentState) -> dict[str, Any]:
        text = state.get("draft_response", "")
        recommendations = state.get("recommendations", [])
        failed: GuardrailResult | None = None
        for guardrail in self.output_guardrails:
            result = guardrail.check({**state, "draft_response": text})
            if not result.passed:
                failed = result
                text = result.sanitized_text or prompts.OUTPUT_FALLBACK
                recommendations = []
                break
            if result.sanitized_text is not None:
                text = result.sanitized_text
        return {"messages": [AIMessage(text)], "draft_response": "",
                "recommendations": recommendations, "guardrail_result": failed}

    # ---- preference understanding ----------------------------------------

    def extract_preferences(self, state: AgentState) -> dict[str, Any]:
        current = state.get("preferences") or UserPreferences()
        text = latest_user_text(state.get("messages", []))
        if not text.strip():
            return {"preferences": current}
        try:
            stated = self.extractor.extract(text, current, state.get("messages", []))
            return {"preferences": merge_preferences(current, stated)}
        except (ValueError, ValidationError):
            # Unusable extraction (e.g. contradictory values): keep what we know.
            return {"preferences": current}

    def clarify(self, state: AgentState) -> dict[str, Any]:
        preferences = state.get("preferences") or UserPreferences()
        asked = list(state.get("asked_slots", []))
        slot = missing_slot(preferences, asked) or "product_type"
        parts = [prompts.CLARIFY_QUESTIONS[slot]]
        asked = _add(asked, slot)
        if preferences.max_price is None and preferences.min_price is None and "budget" not in asked:
            parts.append(prompts.BUDGET_HINT)
            asked = _add(asked, "budget")
        return {"draft_response": "\n\n".join(parts), "asked_slots": asked,
                "clarification_count": state.get("clarification_count", 0) + 1,
                "recommendations": []}

    # ---- grounded recommendation -----------------------------------------

    def retrieve(self, state: AgentState) -> dict[str, Any]:
        preferences = state.get("preferences") or UserPreferences()
        # Disliked products are never shown again; liked ones are known already.
        skip_ids = set(state.get("disliked_ids", [])) | set(state.get("liked_ids", []))
        excluded = [re.compile(rf"\b{re.escape(_singular(k.casefold()))}s?\b")
                    for k in preferences.excluded_keywords]
        query = (preferences.search_query() or latest_user_text(state.get("messages", []))
                 or "video game")
        filters = preferences.search_filters()
        liked_keys = {_title_key(title) for title in self._liked_titles(state)}

        def keep(metadata: dict[str, Any]) -> bool:
            title = metadata.get("title", "").casefold()
            return not (metadata.get("item_id") in skip_ids or any(p.search(title) for p in excluded)
                        or type_conflict(preferences.product_type, metadata.get("categories") or []))

        # Some candidates are removed after the search. A small fetch stays on
        # the retriever's fast path; only if too few survive, fetch more.
        items: list[dict[str, Any]] = []
        for fetch in (2 * self.k + len(skip_ids), FETCH_K):
            try:
                documents = self.retriever.search(query, filters=filters, k=min(fetch, FETCH_K))
            except ValueError:
                documents = []
            items, seen_titles = [], set(liked_keys)
            for document in documents:
                metadata = dict(document.metadata)
                key = _title_key(metadata.get("title", ""))
                if key in seen_titles:  # same product listed under several IDs
                    continue
                seen_titles.add(key)
                if keep(metadata):
                    items.append({**metadata, "matched_text": document.page_content})
            if len(items) >= self.k or len(documents) < fetch:
                break  # enough, or the catalog has no more matches anyway
        if wanted := wanted_kind(preferences.product_type):  # label-confirmed type first
            items.sort(key=lambda item: product_kind(item.get("categories") or []) != wanted)
        if preferences.brand:  # brand is not a catalog filter -> rank brand matches first
            brand = preferences.brand.casefold()
            items.sort(key=lambda item: (item.get("brand") or "").casefold() != brand)
        return {"retrieved_items": items[: self.k]}

    def recommend(self, state: AgentState) -> dict[str, Any]:
        preferences = state.get("preferences") or UserPreferences()
        products = state.get("retrieved_items", [])
        # A new round of questions may start after recommendations, but slots
        # already asked stay asked for the whole session (no repeated questions).
        reset = {"clarification_count": 0}
        if not products:
            text = prompts.NO_RESULTS.format(constraints=describe_constraints(preferences))
            return {**reset, "recommendations": [], "draft_response": text}

        response = self.recommender.recommend(preferences, products, liked=self._liked_titles(state))
        # Basic grounding: only items that were actually retrieved (Phase 3 verifies fully).
        known = {product["item_id"] for product in products}
        grounded: list[RecommendationItem] = [r for r in response.recommendations if r.item_id in known]
        response = response.model_copy(update={"recommendations": grounded})
        if not grounded:
            text = prompts.NO_RESULTS.format(constraints=describe_constraints(preferences))
            return {**reset, "recommendations": [], "draft_response": text}
        asked = list(state.get("asked_slots", []))
        option = proactive_option(preferences, products, asked)
        if option is not None:
            asked = _add(asked, option[0])
        text = format_recommendations(response, preferences, option[1] if option else None)
        return {**reset, "recommendations": grounded, "draft_response": text, "asked_slots": asked}


    def _liked_titles(self, state: AgentState, limit: int = 5) -> list[str]:
        titles = []
        for item_id in state.get("liked_ids", [])[-limit:]:
            if (product := self.retriever.get_by_id(item_id)) is not None:
                titles.append(product.metadata["title"])
        return titles


def _shorten(text: str, limit: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rsplit(" ", 1)[0] + "…"


# Words that differ between listings of the same product ("Carnival Games Switch" vs
# "Carnival Games (Nintendo Switch) [Digital Code]"); ignored when comparing titles.
_LISTING_WORDS = {"nintendo", "switch", "playstation", "ps4", "ps5", "xbox", "one", "series", "x", "s",
                  "pc", "digital", "code", "download", "in", "a", "box", "standard", "edition", "version"}


def _title_key(title: str) -> str:
    """Same key for different listings of the same product."""
    words = re.findall(r"[a-z0-9]+", title.casefold())
    return "".join(w for w in words if w not in _LISTING_WORDS) or "".join(words)


def _singular(word: str) -> str:
    """'shooters' -> 'shooter', so the pattern matches both forms."""
    return word[:-1] if len(word) > 3 and word.endswith("s") and not word.endswith("ss") else word


def _add(values: list[str], value: str) -> list[str]:
    return values if value in values else [*values, value]
