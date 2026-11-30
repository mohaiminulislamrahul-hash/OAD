"""Platform vocabulary: user wording -> exact catalog category label.

The retriever's category filter only accepts exact catalog labels; an
unknown label silently returns no products. All labels below were verified
against the full Video_Games catalog (product counts from the 137,260-product
build on 2026-11-26). Generic family names ("PlayStation", "Xbox",
"Nintendo") are deliberately NOT mapped to a single console, because the
catalog uses them for different things (e.g. "PlayStation" = the original
PS1); the agent asks which console instead.
"""

from __future__ import annotations

import re

# Exact catalog label -> number of products (documentation + tests).
PLATFORM_LABELS: dict[str, int] = {
    # current
    "PC": 37499, "Nintendo Switch": 12350, "PlayStation 4": 10145, "Xbox One": 6916,
    "PlayStation 5": 2001, "Xbox Series X & S": 646, "Mac": 1356, "Virtual Reality": 3080,
    # legacy ("Legacy Systems" in the catalog, ~37% of all products)
    "PlayStation 3": 4844, "PlayStation 2": 3287, "PlayStation": 2974, "PlayStation Vita": 1256,
    "Xbox 360": 5429, "Xbox": 2804,
    "Wii": 5733, "Wii U": 1067, "Nintendo DS": 4295, "Nintendo 3DS & 2DS": 3805,
    "Game Boy Advance": 1990, "Game Boy Color": 780, "Game Boy": 447,
    "Nintendo 64": 1164, "Super Nintendo": 1118, "Nintendo NES": 1610,
    "Sega Genesis": 986, "Sega Dreamcast": 443, "Sega Saturn": 394,
}

# Lower-case user wording -> label. Matched as whole words, longest first.
PLATFORM_ALIASES: dict[str, str] = {
    "ps5": "PlayStation 5", "playstation 5": "PlayStation 5",
    "ps4": "PlayStation 4", "playstation 4": "PlayStation 4",
    "ps3": "PlayStation 3", "playstation 3": "PlayStation 3",
    "ps2": "PlayStation 2", "playstation 2": "PlayStation 2",
    "ps1": "PlayStation", "psx": "PlayStation", "playstation 1": "PlayStation",
    "ps vita": "PlayStation Vita", "vita": "PlayStation Vita",
    "switch": "Nintendo Switch", "nintendo switch": "Nintendo Switch",
    "xbox series x": "Xbox Series X & S", "xbox series s": "Xbox Series X & S",
    "xbox series": "Xbox Series X & S", "series x": "Xbox Series X & S",
    "xbox one": "Xbox One", "xbox 360": "Xbox 360", "original xbox": "Xbox",
    "wii u": "Wii U", "wii": "Wii",
    "3ds": "Nintendo 3DS & 2DS", "2ds": "Nintendo 3DS & 2DS", "nintendo 3ds": "Nintendo 3DS & 2DS",
    "nintendo ds": "Nintendo DS", "ds": "Nintendo DS",
    "game boy advance": "Game Boy Advance", "gba": "Game Boy Advance",
    "game boy color": "Game Boy Color", "gameboy color": "Game Boy Color",
    "game boy": "Game Boy", "gameboy": "Game Boy",
    "n64": "Nintendo 64", "nintendo 64": "Nintendo 64",
    "snes": "Super Nintendo", "super nintendo": "Super Nintendo",
    "nes": "Nintendo NES",
    "genesis": "Sega Genesis", "mega drive": "Sega Genesis",
    "dreamcast": "Sega Dreamcast", "saturn": "Sega Saturn",
    "pc": "PC", "computer": "PC", "laptop": "PC", "windows": "PC", "steam": "PC",
    "mac": "Mac", "macbook": "Mac", "macos": "Mac",
    "vr": "Virtual Reality", "virtual reality": "Virtual Reality",
}

_LABELS_FOLDED = {label.casefold(): label for label in PLATFORM_LABELS}


def find_platform(text: str) -> str | None:
    """First platform mentioned in free text (longest alias wins), else None."""
    text = text.casefold()
    for alias in sorted(PLATFORM_ALIASES, key=len, reverse=True):
        if re.search(rf"(?<!\w){re.escape(alias)}(?!\w)", text):
            return PLATFORM_ALIASES[alias]
    return None


def normalize_platform(value: str | None) -> str | None:
    """Map an LLM- or user-provided platform name to an exact catalog label.

    Accepts exact labels (any case) and known aliases; returns None for
    anything else so an invalid label never reaches the category filter.
    """
    if not value or not value.strip():
        return None
    folded = value.strip().casefold()
    return _LABELS_FOLDED.get(folded) or PLATFORM_ALIASES.get(folded) or find_platform(folded)
