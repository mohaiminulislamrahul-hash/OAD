"""Step 2.4: platform vocabulary and LLM preference extraction (fake LLM, no API calls)."""

import json
import sqlite3
from collections import Counter

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda

from src.agents import create_agent
from src.agents.llm_extractor import LLMPreferenceExtractor
from src.agents.mocks import MockRetriever
from src.agents.platforms import PLATFORM_ALIASES, PLATFORM_LABELS, find_platform, normalize_platform
from src.agents.schemas import PreferenceUpdate, UserPreferences, merge_preferences
from src.utils import config


class FakeStructuredLLM:
    """Stands in for ChatOpenAI: returns queued outputs, records the prompts."""

    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.prompts = []
        self.structured_kwargs = None

    def with_structured_output(self, schema, **kwargs):
        assert schema is PreferenceUpdate
        self.structured_kwargs = kwargs
        return RunnableLambda(self._answer)

    def _answer(self, prompt_value):
        self.prompts.append(prompt_value.to_string())
        output = self.outputs.pop(0)
        if isinstance(output, Exception):
            raise output
        return output


# ---- platform vocabulary ---------------------------------------------------

def test_every_alias_points_to_a_known_label():
    assert set(PLATFORM_ALIASES.values()) <= set(PLATFORM_LABELS)


@pytest.mark.parametrize("text, label", [
    ("cheap ps5 game", "PlayStation 5"),
    ("something for my 3DS", "Nintendo 3DS & 2DS"),
    ("old nintendo ds games", "Nintendo DS"),
    ("snes classics", "Super Nintendo"),
    ("nes classics", "Nintendo NES"),
    ("xbox series x controller", "Xbox Series X & S"),
    ("Xbox 360 racing", "Xbox 360"),
    ("wii u party game", "Wii U"),
    ("a playstation game", None),
    ("an xbox controller", None),
    ("ps5-compatible headset", "PlayStation 5"),
])
def test_find_platform(text, label):
    assert find_platform(text) == label


@pytest.mark.parametrize("value, label", [
    ("PlayStation 5", "PlayStation 5"), ("playstation 5", "PlayStation 5"), ("PS5", "PlayStation 5"),
    ("Nintendo Switch", "Nintendo Switch"), ("Xbox Series X|S", "Xbox Series X & S"),
    ("Atari 2600", None), ("", None), (None, None),
])
def test_normalize_platform(value, label):
    assert normalize_platform(value) == label


@pytest.mark.skipif(not (config.VECTOR_STORE_PATH / "catalog.sqlite3").is_file(),
                    reason="full catalog not built")
def test_platform_labels_exist_in_the_real_catalog():
    counts = Counter()
    with sqlite3.connect(config.VECTOR_STORE_PATH / "catalog.sqlite3") as connection:
        for (payload,) in connection.execute("SELECT payload FROM products"):
            counts.update(json.loads(payload)["categories"])
    missing = [label for label in PLATFORM_LABELS if counts[label] == 0]
    assert missing == []


# ---- LLM extractor ----------------------------------------------------------

def test_llm_output_is_used_and_platform_normalized():
    llm = FakeStructuredLLM(PreferenceUpdate(category="ps5", product_type="game", keywords=["racing"],
                                             max_price=50))
    update = LLMPreferenceExtractor(llm).extract("racing game for my ps5 under 50", UserPreferences())
    assert update.category == "PlayStation 5"
    assert update.keywords == ["racing"] and update.max_price == 50
    assert llm.structured_kwargs == {"method": "function_calling", "include_raw": True}


def test_unknown_platform_becomes_a_keyword_not_a_filter():
    llm = FakeStructuredLLM(PreferenceUpdate(category="Atari 2600", product_type="game"))
    update = LLMPreferenceExtractor(llm).extract("atari games", UserPreferences())
    assert update.category is None
    assert "Atari 2600" in update.keywords


def test_prompt_contains_context_and_platform_labels():
    llm = FakeStructuredLLM(PreferenceUpdate(category="Nintendo Switch"))
    history = [HumanMessage("a game for my kid"), AIMessage("Which platform should it work with?"),
               HumanMessage("the switch")]
    LLMPreferenceExtractor(llm).extract("the switch", UserPreferences(product_type="game"), history)
    prompt = llm.prompts[0]
    assert "Xbox Series X & S" in prompt and "Nintendo 3DS & 2DS" in prompt
    assert '"product_type":"game"' in prompt
    assert "Assistant: Which platform should it work with?" in prompt
    assert prompt.count("the switch") == 1, "latest message is not duplicated in the history"


def test_all_null_llm_output_keeps_earlier_preferences():
    llm = FakeStructuredLLM(PreferenceUpdate())
    current = UserPreferences(category="PC", product_type="headset", max_price=80)
    update = LLMPreferenceExtractor(llm).extract("hmm ok", current)
    assert merge_preferences(current, update) == current


@pytest.mark.parametrize("failure", [TimeoutError("LLMDuckt timeout"), ValueError("invalid JSON"),
                                     {"min_price": 50, "max_price": 10}])
def test_failures_fall_back_to_rule_based_extraction(failure):
    extractor = LLMPreferenceExtractor(FakeStructuredLLM(failure))
    update = extractor.extract("PS5 racing game under $50", UserPreferences())
    assert update.category == "PlayStation 5" and update.max_price == 50
    assert extractor.fallback_calls == 1


def test_agent_runs_with_llm_extractor():
    llm = FakeStructuredLLM(
        PreferenceUpdate(product_type="game", use_case="for my kid"),
        PreferenceUpdate(category="Nintendo Switch"),
    )
    agent = create_agent(retriever=MockRetriever(), extractor=LLMPreferenceExtractor(llm), use_llm=False)
    config_ = {"configurable": {"thread_id": "llm-1"}}
    state = agent.invoke({"messages": [HumanMessage("I need a game for my kid")]}, config_)
    assert state["recommendations"] == [] and "platform" in state["messages"][-1].content
    state = agent.invoke({"messages": [HumanMessage("switch")]}, config_)
    assert state["preferences"].category == "Nintendo Switch"
    assert state["preferences"].product_type == "game"
    assert state["recommendations"]
    assert len(llm.prompts) == 2, "exactly one LLM call per user message"


def test_get_llm_requires_api_key(monkeypatch):
    from src.utils import llm as llm_module
    monkeypatch.setattr(config, "LLMDUCKT_API_KEY", "")
    with pytest.raises(llm_module.LLMNotConfiguredError):
        llm_module.get_llm()
    monkeypatch.setattr(config, "LLMDUCKT_API_KEY", "YOUR-LLMDuckt-API-Key")
    with pytest.raises(llm_module.LLMNotConfiguredError):
        llm_module.get_llm()


def test_get_llm_ollama_needs_no_key(monkeypatch):
    from src.utils import llm as llm_module
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    llm = llm_module.get_llm()
    assert llm.model_name == config.OLLAMA_MODEL and "11434" in str(llm.openai_api_base)
    monkeypatch.setattr(config, "LLM_PROVIDER", "something")
    with pytest.raises(llm_module.LLMNotConfiguredError):
        llm_module.get_llm()


def test_null_strings_from_local_models_are_repaired():
    from langchain_core.messages import AIMessage as Raw
    raw = Raw("", tool_calls=[{"name": "PreferenceUpdate", "id": "1",
                               "args": {"category": "switch", "min_rating": "None", "keywords": None,
                                        "max_price": 40}}])
    llm = FakeStructuredLLM({"raw": raw, "parsed": None, "parsing_error": ValueError("float_parsing")})
    extractor = LLMPreferenceExtractor(llm)
    update = extractor.extract("switch game under 40", UserPreferences())
    assert (update.category, update.min_rating, update.max_price) == ("Nintendo Switch", None, 40)
    assert extractor.fallback_calls == 0


def test_clear_needs_explicit_wording_and_cheaper_is_a_rule():
    current = UserPreferences(category="PC", use_case="for my kid", max_price=40)
    wipe = PreferenceUpdate(clear=["max_price", "use_case"], max_price=13)
    update = LLMPreferenceExtractor(FakeStructuredLLM(wipe)).extract("cheaper please", current)
    assert update.clear == [] and update.max_price == 28
    update = LLMPreferenceExtractor(FakeStructuredLLM(PreferenceUpdate(clear=["max_price"]))).extract(
        "budget doesn't matter", current)
    assert update.clear == ["max_price"]
    update = LLMPreferenceExtractor(FakeStructuredLLM(PreferenceUpdate(max_price=15))).extract(
        "cheaper, under 15", current)
    assert update.max_price == 15


def test_rule_based_fills_key_fields_the_llm_missed():
    llm = FakeStructuredLLM(PreferenceUpdate(use_case="for my kid"), PreferenceUpdate(product_type="headset"))
    extractor = LLMPreferenceExtractor(llm)
    update = extractor.extract("a game for my kid under 40", UserPreferences())
    assert (update.product_type, update.max_price, update.use_case) == ("game", 40, "for my kid")
    update = extractor.extract("a game, no a headset", UserPreferences())
    assert update.product_type == "headset", "LLM values win"


def test_rule_based_keywords_are_kept_when_llm_drops_them():
    llm = FakeStructuredLLM(PreferenceUpdate(category="PlayStation 5", product_type="game", keywords=["co-op"]))
    update = LLMPreferenceExtractor(llm).extract("ps5 co-op racing game under 40", UserPreferences())
    assert update.keywords == ["co-op", "racing"] and update.max_price == 40
