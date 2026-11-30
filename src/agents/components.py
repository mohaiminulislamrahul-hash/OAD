"""Exchangeable building blocks used by the graph nodes (Strategy pattern).

* ``ProductRetriever``     - what the agent needs from the catalog. Phase 1's
                             ``CatalogRetriever`` satisfies it; tests use
                             ``MockRetriever`` (src/agents/mocks.py).
* ``PreferenceExtractor``  - turns a user message into preferences.
* ``Recommender``          - turns retrieved products into recommendations.

The rule-based / template implementations below need no LLM. They keep the
graph runnable and testable offline (LLMDuckt allows only 1,000 prompts per
month) and serve as a fallback. LLM-based versions follow in steps 2.4 / 2.6
and implement the same interfaces, so the graph does not change.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage

from src.agents.platforms import PLATFORM_ALIASES, find_platform
from src.agents.schemas import (
    PreferenceUpdate,
    RecommendationItem,
    RecommendationResponse,
    UserPreferences,
)


@runtime_checkable
class ProductRetriever(Protocol):
    """Catalog access needed by the agent (matches Phase 1's CatalogRetriever)."""

    def search(self, query: str, filters: Mapping[str, Any] | None = None,
               k: int | None = None) -> list[Document]: ...

    def get_by_id(self, item_id: str) -> Document | None: ...


class PreferenceExtractor(ABC):
    @abstractmethod
    def extract(self, message: str, current: UserPreferences,
                history: Sequence[AnyMessage] = ()) -> PreferenceUpdate:
        """Return only what the user stated in ``message``.

        Fields not mentioned stay ``None`` / empty, so ``merge_preferences``
        keeps the earlier values. Withdrawn preferences (e.g. "no budget")
        are listed in ``clear``.
        """


class Recommender(ABC):
    @abstractmethod
    def recommend(self, preferences: UserPreferences, products: Sequence[Mapping[str, Any]],
                  liked: Sequence[str] = ()) -> RecommendationResponse:
        """Pick from ``products`` (catalog metadata dicts) and explain why.

        ``liked`` holds titles of products the user liked in this session.
        Must never return an item that is not in ``products``.
        """


def product_to_item(product: Mapping[str, Any], explanation: str) -> RecommendationItem:
    """Recommendation card built from catalog data; only ``explanation`` is generated."""
    return RecommendationItem(
        item_id=product["item_id"], title=product["title"],
        description=(product.get("description") or "")[:300],
        price=product.get("price"), currency=product.get("currency") or "USD",
        average_rating=product.get("average_rating"), rating_number=product.get("rating_number"),
        brand=product.get("brand"), image_url=product.get("image_url"),
        features=list(product.get("features") or [])[:3],
        explanation=explanation,
    )


# --------------------------------------------------------------------------
# Offline rule-based extractor
# --------------------------------------------------------------------------

PRODUCT_TYPES: dict[str, str] = {
    "game": "game", "games": "game",
    "headset": "headset", "headphones": "headset",
    "controller": "controller", "gamepad": "controller",
    "keyboard": "keyboard", "mouse": "mouse",
    "racing wheel": "racing wheel", "steering wheel": "racing wheel",
    "console": "console", "charger": "charger", "charging station": "charger",
}

GENRES = ["racing", "shooter", "rpg", "adventure", "puzzle", "sports", "horror",
          "strategy", "platformer", "fighting", "simulation", "co-op", "multiplayer",
          "wireless", "rgb", "mechanical", "kids", "family"]

_NUMBER = r"\$?\s*(\d+(?:[.,]\d+)?)\s*(?:\$|usd|dollars?|euros?|€)?"


def _find_alias(text: str, aliases: Mapping[str, str]) -> str | None:
    # Longest alias first so "nintendo switch" beats "switch".
    for alias in sorted(aliases, key=len, reverse=True):
        if re.search(rf"\b{re.escape(alias)}\b", text):
            return aliases[alias]
    return None


def _to_float(value: str) -> float:
    return float(value.replace(",", "."))


class RuleBasedPreferenceExtractor(PreferenceExtractor):
    """Keyword/regex extractor. Cheap and predictable, but limited."""

    def extract(self, message: str, current: UserPreferences,
                history: Sequence[AnyMessage] = ()) -> PreferenceUpdate:
        # "switch to PC" means changing platform, not Nintendo Switch.
        text = re.sub(r"\bswitch(?:ing)? (?:over )?to\b", "change to", message.casefold())
        found: dict[str, Any] = {}

        if platform := find_platform(text):
            found["category"] = platform
        if product_type := _find_alias(text, PRODUCT_TYPES):
            found["product_type"] = product_type
        if match := re.search(r"\bfor (?:my |a |an )?(\w+(?: (?!under|below|over|between|with|and|no\b|up\b)\w+)?)\b", text):
            subject = match.group(1)
            if not any(alias in subject for alias in [*PLATFORM_ALIASES, *PRODUCT_TYPES]):
                found["use_case"] = f"for {subject}"
        if "gift" in text or "present" in text:
            found["use_case"] = found.get("use_case") or "gift"

        if match := re.search(rf"between\s*{_NUMBER}\s*(?:and|-|to)\s*{_NUMBER}", text):
            found["min_price"], found["max_price"] = _to_float(match.group(1)), _to_float(match.group(2))
        elif match := re.search(rf"(?:under|below|less than|max(?:imum)?|up to|budget(?: of| is)?)\s*{_NUMBER}", text):
            found["max_price"] = _to_float(match.group(1))
        elif match := re.search(rf"(?:over|above|more than|at least)\s*{_NUMBER}(?!\s*stars?)", text):
            found["min_price"] = _to_float(match.group(1))
        if re.search(r"\b(no|any) (budget|price)\b|price doesn'?t matter", text):
            found.pop("min_price", None)
            found.pop("max_price", None)
            found["clear"] = ["min_price", "max_price"]
        elif re.search(r"\bcheaper\b", text) and current.max_price:
            found["max_price"] = round(current.max_price * 0.7, 2)

        if match := re.search(r"(\d(?:\.\d)?)\s*(?:\+\s*)?stars?", text):
            found["min_rating"] = min(5.0, float(match.group(1)))
        elif re.search(r"\b(well|highly|best|top)[- ]rated\b", text):
            found["min_rating"] = 4.0

        # Only known terms can be excluded ("not sure" must not exclude "sure").
        known_terms = {*GENRES, *PRODUCT_TYPES}
        excluded = [word for word in re.findall(r"\b(?:no|not|without)\s+([\w-]+)", text)
                    if word in known_terms]
        keywords = [genre for genre in GENRES if re.search(rf"\b{re.escape(genre)}\b", text)
                    and genre not in excluded]
        if keywords:
            found["keywords"] = keywords
        if excluded:
            found["excluded_keywords"] = excluded
        return PreferenceUpdate(**found)


# --------------------------------------------------------------------------
# Offline template recommender
# --------------------------------------------------------------------------

class TemplateRecommender(Recommender):
    """Explains each retrieved product by comparing its metadata with the preferences."""

    def __init__(self, max_items: int = 3):
        self.max_items = max_items

    def recommend(self, preferences: UserPreferences, products: Sequence[Mapping[str, Any]],
                  liked: Sequence[str] = ()) -> RecommendationResponse:
        items = [self._item(preferences, product) for product in products[: self.max_items]]
        if not items:
            return RecommendationResponse(summary="I couldn't find matching products in the catalog.")
        return RecommendationResponse(
            recommendations=items,
            summary=(f"Here are {len(items)} products" if len(items) > 1 else "Here is 1 product")
            + " from the catalog that fit what you told me:",
        )

    @staticmethod
    def _item(preferences: UserPreferences, product: Mapping[str, Any]) -> RecommendationItem:
        reasons = []
        categories = product.get("categories") or []
        if preferences.category and preferences.category.casefold() in {c.casefold() for c in categories}:
            reasons.append(f"it is listed for {preferences.category}")
        # "Video Games" is the top-level category of every product, so it says nothing.
        searchable = " ".join([product.get("title", ""), product.get("description", ""),
                               *product.get("features", []),
                               *(c for c in categories if c.casefold() != "video games")]).casefold()
        matched = [k for k in [preferences.product_type, *preferences.keywords]
                   if k and re.search(rf"\b{re.escape(k.casefold())}s?\b", searchable)]
        if matched:
            reasons.append("it matches your wish for " + ", ".join(matched))
        price = product.get("price")
        if price is not None and preferences.max_price is not None:
            reasons.append(f"at ${price:.2f} it is within your budget of ${preferences.max_price:.0f}")
        rating, count = product.get("average_rating"), product.get("rating_number")
        if rating is not None:
            votes = f" from {count:,} ratings" if count else ""
            reasons.append(f"customers rate it {rating:.1f}/5{votes}")
        if preferences.brand and (product.get("brand") or "").casefold() == preferences.brand.casefold():
            reasons.append(f"it is made by {preferences.brand}")
        explanation = ("Recommended because " + "; ".join(reasons) + ".") if reasons else \
            "Closest match in the catalog to your request."
        return product_to_item(product, explanation)
