"""Step 2.1: preference model, merging across turns, rule-based extraction."""

import pytest
from pydantic import ValidationError

from src.agents.components import RuleBasedPreferenceExtractor
from src.agents.schemas import Feedback, PreferenceUpdate, UserPreferences, merge_preferences


def test_unmentioned_fields_keep_their_old_value():
    old = UserPreferences(category="PlayStation 5", product_type="game", max_price=50)
    merged = merge_preferences(old, PreferenceUpdate(min_rating=4))
    assert merged == UserPreferences(category="PlayStation 5", product_type="game",
                                     max_price=50, min_rating=4)


def test_newly_stated_value_overrides_old_value():
    old = UserPreferences(category="PlayStation 5", max_price=50)
    assert merge_preferences(old, PreferenceUpdate(category="Nintendo Switch")).category == "Nintendo Switch"


def test_clear_removes_earlier_values():
    old = UserPreferences(max_price=50, min_price=10, keywords=["rpg"], category="PC")
    merged = merge_preferences(old, PreferenceUpdate(clear=["min_price", "max_price", "keywords"]))
    assert merged == UserPreferences(category="PC")


def test_update_with_all_fields_null_keeps_everything():
    """LLM structured output usually returns every field, null when not mentioned."""
    old = UserPreferences(category="PC", product_type="game", max_price=30, keywords=["rpg"])
    llm_like = PreferenceUpdate.model_validate({name: None for name in UserPreferences.model_fields
                                                if name not in ("keywords", "excluded_keywords")}
                                               | {"keywords": [], "excluded_keywords": [], "clear": []})
    assert merge_preferences(old, llm_like) == old


def test_preferences_accumulate_over_three_turns():
    prefs = UserPreferences()
    for stated in [PreferenceUpdate(product_type="game"),
                   PreferenceUpdate(category="PC", keywords=["rpg"]),
                   PreferenceUpdate(max_price=30, keywords=["open world"])]:
        prefs = merge_preferences(prefs, stated)
    assert prefs == UserPreferences(product_type="game", category="PC",
                                    keywords=["rpg", "open world"], max_price=30)


def test_keywords_and_exclusions_replace_each_other():
    prefs = merge_preferences(UserPreferences(keywords=["shooter", "multiplayer"]),
                              PreferenceUpdate(excluded_keywords=["shooter"]))
    assert prefs.keywords == ["multiplayer"] and prefs.excluded_keywords == ["shooter"]
    prefs = merge_preferences(prefs, PreferenceUpdate(keywords=["Shooter"]))
    assert prefs.keywords == ["multiplayer", "Shooter"] and prefs.excluded_keywords == []


def test_contradicting_price_range_keeps_the_newest_bound():
    old = UserPreferences(min_price=30)
    merged = merge_preferences(old, PreferenceUpdate(max_price=20))
    assert merged.max_price == 20 and merged.min_price is None


def test_invalid_preferences_are_rejected():
    with pytest.raises(ValidationError):
        UserPreferences(min_price=50, max_price=10)
    with pytest.raises(ValidationError):
        UserPreferences(min_rating=7)
    with pytest.raises(ValidationError):
        Feedback(action="love", item_id="X")


def test_search_filters_and_query():
    prefs = UserPreferences(category="PC", product_type="headset", keywords=["wireless"],
                            brand="HyperX", max_price=80, min_rating=4)
    assert prefs.search_filters() == {"category": "PC", "max_price": 80, "min_rating": 4}
    assert prefs.search_query() == "headset HyperX wireless"


@pytest.mark.parametrize("message, expected", [
    ("PS5 racing game under $50", dict(category="PlayStation 5", product_type="game",
                                      keywords=["racing"], max_price=50)),
    ("wireless headset for pc, at least 4 stars", dict(category="PC", product_type="headset",
                                                       keywords=["wireless"], min_rating=4)),
    ("something for nintendo switch between 20 and 40 dollars",
     dict(category="Nintendo Switch", min_price=20, max_price=40)),
    ("a gift for my nephew", dict(use_case="for nephew")),
    ("no budget", dict(min_price=None, max_price=None, clear=["min_price", "max_price"])),
    ("not sure, no idea", dict(excluded_keywords=[], keywords=[], product_type=None)),
    ("no shooter games please", dict(excluded_keywords=["shooter"], product_type="game")),
    ("actually switch to pc", dict(category="PC")),
])
def test_rule_based_extractor(message, expected):
    stated = RuleBasedPreferenceExtractor().extract(message, UserPreferences())
    assert stated.model_dump(include=set(expected)) == expected


def test_rule_based_extractor_cheaper_lowers_current_budget():
    stated = RuleBasedPreferenceExtractor().extract("cheaper please", UserPreferences(max_price=50))
    assert stated.max_price == 35
    assert stated.model_dump(exclude_defaults=True) == {"max_price": 35}


def test_use_case_does_not_swallow_price_words():
    from src.agents.components import RuleBasedPreferenceExtractor
    update = RuleBasedPreferenceExtractor().extract("switch game for my kid under 40", UserPreferences())
    assert update.use_case == "for kid" and update.max_price == 40
