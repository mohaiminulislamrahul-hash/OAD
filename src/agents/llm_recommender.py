"""LLM-based recommendation with explanations (step 2.6).

The LLM only *chooses* among the retrieved candidates (by number) and writes
an explanation per pick. Every product field shown to the user (title,
price, rating, ...) is copied from the catalog record in code, so the LLM
cannot invent products or numbers on the cards. On any failure, or if no
valid pick comes back, the template recommender is used instead.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from src.agents import prompts
from src.agents.components import Recommender, TemplateRecommender, product_to_item
from src.agents.schemas import RecommendationResponse, UserPreferences
from src.utils.llm import parse_structured

logger = logging.getLogger(__name__)


class Pick(BaseModel):
    ref: int = Field(description="Number of the chosen candidate, e.g. 2 for [2]")
    explanation: str = Field(description="1-2 sentences why it fits the user, using only given facts")


class RecommendationPicks(BaseModel):
    """Structured LLM output: which candidates, in which order, and why."""

    summary: str = Field(description="One short sentence introducing the picks")
    picks: list[Pick] = Field(default_factory=list)


def _fmt(value: Any, template: str, unknown: str = "unknown") -> str:
    return template.format(value) if value is not None else unknown


def format_candidate(number: int, product: Mapping[str, Any]) -> str:
    """Compact, prompt-friendly text of one catalog product."""
    categories = [c for c in product.get("categories") or [] if c.casefold() != "video games"]
    rating = product.get("average_rating")
    votes = f" ({product['rating_number']:,} ratings)" if rating is not None and product.get("rating_number") else ""
    lines = [
        f"[{number}] {product.get('title', '')}",
        f"    price: {_fmt(product.get('price'), '${:.2f}')} | rating: {_fmt(rating, '{:.1f}/5')}{votes}"
        f" | brand: {product.get('brand') or 'unknown'}",
        f"    categories: {', '.join(categories) or 'none'}",
    ]
    if features := [f[:150] for f in (product.get("features") or [])[:3]]:
        lines.append(f"    features: {' / '.join(features)}")
    if description := (product.get("description") or "")[:300]:
        lines.append(f"    description: {description}")
    return "\n".join(lines)


class LLMRecommender(Recommender):
    def __init__(self, llm: BaseChatModel, fallback: Recommender | None = None,
                 max_items: int = 3, method: str = "function_calling"):
        self.chain = (
            ChatPromptTemplate.from_messages([
                ("system", prompts.RECOMMENDATION_SYSTEM_PROMPT),
                ("human", prompts.RECOMMENDATION_USER_PROMPT),
            ])
            | llm.with_structured_output(RecommendationPicks, method=method, include_raw=True)
        )
        self.fallback = fallback or TemplateRecommender(max_items=max_items)
        self.max_items = max_items
        self.llm_calls = 0
        self.fallback_calls = 0

    @classmethod
    def from_config(cls) -> "LLMRecommender":
        from src.utils.llm import get_llm
        return cls(get_llm())

    def recommend(self, preferences: UserPreferences, products: Sequence[Mapping[str, Any]],
                  liked: Sequence[str] = ()) -> RecommendationResponse:
        if not products:
            return self.fallback.recommend(preferences, products, liked)
        try:
            self.llm_calls += 1
            result = self.chain.invoke({
                "max_items": self.max_items,
                "preferences": preferences.model_dump_json(exclude_defaults=True) or "{}",
                "liked": "; ".join(liked) or "none",
                "candidates": "\n".join(format_candidate(n, p) for n, p in enumerate(products, 1)),
            })
            result = parse_structured(result, RecommendationPicks)
            items, used = [], set()
            for pick in result.picks:
                # Drop references to non-existent or repeated candidates.
                if 1 <= pick.ref <= len(products) and pick.ref not in used and pick.explanation.strip():
                    used.add(pick.ref)
                    items.append(product_to_item(products[pick.ref - 1], pick.explanation.strip()))
            if not items:
                raise ValueError("LLM returned no valid picks")
            return RecommendationResponse(recommendations=items[: self.max_items],
                                          summary=result.summary.strip() or "Here is what I found:")
        except Exception as error:  # noqa: BLE001 - any LLM failure -> template fallback
            logger.warning("LLM recommendation failed (%s); using template fallback", error)
            self.fallback_calls += 1
            return self.fallback.recommend(preferences, products, liked)
