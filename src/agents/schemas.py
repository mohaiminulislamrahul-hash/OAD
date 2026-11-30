"""Pydantic models for preferences, feedback and recommendations.

These models form the contract between the agent (Phase 2), the guardrails
(Phase 3, e.g. catalog verification via ``item_id``) and the UI (Phase 4,
product cards and feedback buttons).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


class UserPreferences(BaseModel):
    """Everything the user has told us about what they want, in this session.

    Unknown values stay ``None`` / empty. ``category`` must be an exact catalog
    category label (the retriever's category filter), e.g. ``"PC"`` or
    ``"Nintendo Switch"``; free-text wishes go to ``product_type``,
    ``use_case`` and ``keywords`` and are used as the semantic search query.
    """

    category: str | None = Field(default=None, description="Exact catalog category label, usually the platform")
    product_type: str | None = Field(default=None, description="What kind of item, e.g. 'game', 'headset'")
    use_case: str | None = Field(default=None, description="Purpose or context, e.g. 'gift for a 10 year old'")
    keywords: list[str] = Field(default_factory=list, description="Further wishes, e.g. 'racing', 'wireless'")
    excluded_keywords: list[str] = Field(default_factory=list, description="Things the user does not want")
    brand: str | None = None
    min_price: float | None = Field(default=None, ge=0)
    max_price: float | None = Field(default=None, ge=0)
    min_rating: float | None = Field(default=None, ge=0, le=5)

    @model_validator(mode="after")
    def _price_range_is_ordered(self) -> "UserPreferences":
        if self.min_price is not None and self.max_price is not None and self.min_price > self.max_price:
            raise ValueError("min_price must not exceed max_price")
        return self

    def is_empty(self) -> bool:
        return self == UserPreferences()

    def search_filters(self) -> dict[str, float | str]:
        """Translate preferences into the retriever's hard filters."""
        filters = {
            "category": self.category,
            "min_price": self.min_price,
            "max_price": self.max_price,
            "min_rating": self.min_rating,
        }
        return {name: value for name, value in filters.items() if value is not None}

    def search_query(self) -> str:
        """Free-text part of the preferences, used for semantic search."""
        parts = [self.product_type, self.brand, self.use_case, *self.keywords]
        return " ".join(part for part in parts if part).strip()


ClearableField = Literal["category", "product_type", "use_case", "brand", "min_price",
                         "max_price", "min_rating", "keywords", "excluded_keywords"]


class PreferenceUpdate(UserPreferences):
    """What the user said in ONE message (output of a PreferenceExtractor).

    ``None`` / empty means "not mentioned in this message" - never "remove".
    Removing an earlier preference ("no budget", "any platform") is explicit
    via ``clear``. This also works with LLM structured output, which
    typically fills every field with null.
    """

    clear: list[ClearableField] = Field(
        default_factory=list, description="Earlier preferences the user explicitly withdrew"
    )


def merge_preferences(old: UserPreferences, new: PreferenceUpdate) -> UserPreferences:
    """Combine preferences from earlier turns with the ones stated just now.

    * Fields listed in ``new.clear`` are reset first.
    * Every non-empty value in ``new`` overrides the old value; fields not
      mentioned (``None``) keep their old value.
    * Keyword lists are accumulated; newly excluded keywords are removed from
      the wish list and vice versa.
    * If the merged price range becomes contradictory, the bound stated in
      this turn wins and the other bound is dropped.
    """
    merged = old.model_dump()
    for name in new.clear:
        merged[name] = [] if name in ("keywords", "excluded_keywords") else None
    for name in UserPreferences.model_fields:
        value = getattr(new, name)
        if name not in ("keywords", "excluded_keywords") and value is not None:
            merged[name] = value

    excluded = _unique(
        [k for k in merged["excluded_keywords"] if k.casefold() not in _folded(new.keywords)]
        + new.excluded_keywords
    )
    keywords = _unique(merged["keywords"] + new.keywords)
    merged["excluded_keywords"] = excluded
    merged["keywords"] = [k for k in keywords if k.casefold() not in _folded(excluded)]

    low, high = merged["min_price"], merged["max_price"]
    if low is not None and high is not None and low > high:
        if new.max_price is not None:
            merged["min_price"] = None
        else:
            merged["max_price"] = None
    return UserPreferences(**merged)


def _folded(values: list[str]) -> set[str]:
    return {value.casefold() for value in values}


def _unique(values: list[str]) -> list[str]:
    seen: dict[str, str] = {}
    for value in values:
        value = value.strip()
        if value and value.casefold() not in seen:
            seen[value.casefold()] = value
    return list(seen.values())


class Feedback(BaseModel):
    """A button click from the UI (or ``/like`` in the CLI) on one product."""

    action: Literal["like", "dislike"]
    item_id: str = Field(min_length=1)


class RecommendationItem(BaseModel):
    """One recommended product: catalog data plus a 'why this item' explanation.

    All product fields are copied from the catalog record with this
    ``item_id``; only ``explanation`` is generated.
    """

    item_id: str = Field(description="Catalog item identifier (Amazon parent_asin)")
    title: str
    description: str = ""
    price: float | None = None
    currency: str = "USD"
    average_rating: float | None = None
    rating_number: int | None = None
    brand: str | None = None
    image_url: str | None = None
    features: list[str] = Field(default_factory=list, description="A few key features")
    explanation: str = Field(description="Why this item matches the user's preferences")


class RecommendationResponse(BaseModel):
    """Structured output of the recommendation step."""

    recommendations: list[RecommendationItem] = Field(default_factory=list)
    summary: str = Field(description="Short text introducing the recommendation set")
