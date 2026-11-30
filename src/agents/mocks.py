"""In-memory stand-in for Phase 1's CatalogRetriever.

Lets the agent run and be tested without building the 137k-product index.
It mimics the real retriever's contract: same methods, hard filters
(unknown prices/ratings never satisfy numeric filters, case-insensitive exact
category labels), distinct products, ``[]`` / ``None`` when nothing matches.
Ranking is naive keyword overlap instead of semantic similarity.
"""

from __future__ import annotations

from typing import Any, Mapping

from langchain_core.documents import Document

from src.rag.catalog import Product

SAMPLE_PRODUCTS: list[Product] = [
    Product(item_id="MOCK-RACE-PS5", title="Speed Rivals: Turbo Edition (PS5)",
            description="Arcade racing game with split-screen multiplayer and 40 tracks.",
            features=["Split-screen co-op", "40 tracks", "Family friendly"],
            categories=["Video Games", "PlayStation 5", "Games"],
            price=39.99, average_rating=4.5, rating_number=1830, brand="Rival Studios"),
    Product(item_id="MOCK-RACE-SWITCH", title="Kart Mayhem Deluxe - Nintendo Switch",
            description="Colourful kart racing game for kids and families.",
            features=["Up to 4 players", "Kids mode"],
            categories=["Video Games", "Nintendo Switch", "Games"],
            price=49.99, average_rating=4.8, rating_number=12045, brand="Fun Factory"),
    Product(item_id="MOCK-RPG-PC", title="Chronicles of Ember - PC",
            description="Open-world fantasy RPG with a 60 hour story campaign.",
            features=["Open world", "Single player"],
            categories=["Video Games", "PC", "Games"],
            price=29.99, average_rating=4.3, rating_number=950, brand="Ember Works"),
    Product(item_id="MOCK-SHOOTER-PS5", title="Frontline Ops (PS5)",
            description="Tactical online shooter with ranked multiplayer.",
            features=["Online multiplayer", "Ranked mode"],
            categories=["Video Games", "PlayStation 5", "Games"],
            price=59.99, average_rating=3.9, rating_number=4200, brand="Grid Games"),
    Product(item_id="MOCK-HEADSET-PC", title="AeroSound Wireless Gaming Headset",
            description="Wireless headset with noise-cancelling microphone for PC and consoles.",
            features=["2.4GHz wireless", "Noise-cancelling mic", "30h battery"],
            categories=["Video Games", "PC", "Accessories", "Headsets"],
            price=49.0, average_rating=4.4, rating_number=2310, brand="AeroSound"),
    Product(item_id="MOCK-HEADSET-NOPRICE", title="BassCore Wired Headset",
            description="Wired stereo headset with microphone.",
            features=["3.5mm jack"], categories=["Video Games", "PC", "Accessories", "Headsets"],
            price=None, average_rating=4.1, rating_number=310, brand="BassCore"),
    Product(item_id="MOCK-KEYBOARD-PC", title="Clicky RGB Mechanical Gaming Keyboard",
            description="Compact mechanical keyboard with blue switches and RGB lighting.",
            features=["Blue switches", "RGB backlight", "61 keys"],
            categories=["Video Games", "PC", "Accessories", "Gaming Keyboards"],
            price=36.61, average_rating=4.2, rating_number=780, brand="Clicky"),
    Product(item_id="MOCK-CONTROLLER-SWITCH", title="ProPad Wireless Controller for Switch",
            description="Wireless controller with motion controls and rumble.",
            features=["Motion controls", "Rumble", "Turbo button"],
            categories=["Video Games", "Nintendo Switch", "Accessories", "Controllers"],
            price=24.99, average_rating=4.0, rating_number=5600, brand="ProPad"),
    Product(item_id="MOCK-WHEEL-PC", title="DriveMaster Racing Wheel with Pedals",
            description="Racing wheel with pedals and shifter for PC, PS4 and Xbox.",
            features=["270 degree rotation", "Pedals and shifter"],
            categories=["Video Games", "PC", "Accessories", "Controllers", "Racing Wheels"],
            price=179.99, average_rating=4.1, rating_number=640, brand="DriveMaster"),
    Product(item_id="MOCK-PUZZLE-SWITCH", title="Block Logic Puzzle Party - Switch",
            description="Relaxing puzzle game with local co-op for the whole family.",
            features=["Local co-op", "200 puzzles"],
            categories=["Video Games", "Nintendo Switch", "Games"],
            price=19.99, average_rating=4.6, rating_number=2100, brand="Fun Factory"),
]


class MockRetriever:
    """Same interface as ``CatalogRetriever`` over ``SAMPLE_PRODUCTS``."""

    def __init__(self, products: list[Product] | None = None, k: int = 5):
        self.products = {p.item_id: p for p in (products if products is not None else SAMPLE_PRODUCTS)}
        self.k = k
        self.calls: list[dict[str, Any]] = []  # for tests: what the agent asked for

    def get_by_id(self, item_id: str) -> Document | None:
        product = self.products.get(item_id.strip()) if isinstance(item_id, str) else None
        return product.as_document() if product else None

    def search(self, query: str, filters: Mapping[str, Any] | None = None,
               k: int | None = None) -> list[Document]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a nonempty string")
        filters = dict(filters or {})
        self.calls.append({"query": query, "filters": filters, "k": k})
        words = set(query.casefold().split()) - {"a", "an", "the", "for", "my", "with", "and", "of"}
        matches = [p for p in self.products.values() if self._passes(p, filters)]
        matches.sort(key=lambda p: -len(words & set(p.search_text().casefold().split())))
        return [p.as_document() for p in matches[: k or self.k]]

    @staticmethod
    def _passes(product: Product, filters: Mapping[str, Any]) -> bool:
        if "min_price" in filters and (product.price is None or product.price < filters["min_price"]):
            return False
        if "max_price" in filters and (product.price is None or product.price > filters["max_price"]):
            return False
        if "min_rating" in filters and (product.average_rating is None
                                        or product.average_rating < filters["min_rating"]):
            return False
        if "category" in filters:
            wanted = filters["category"].strip().casefold()
            if wanted not in {c.casefold() for c in product.categories}:
                return False
        return True
