"""Step 2.2: graph routing, guardrail hooks, feedback, session memory (offline, no LLM)."""

import itertools

from langchain_core.messages import AIMessage, HumanMessage

from src.agents import create_agent as _create_agent
from src.agents.components import ProductRetriever, Recommender
from src.agents.mocks import MockRetriever
from src.agents.schemas import RecommendationItem, RecommendationResponse, UserPreferences
from src.guardrails.base import Guardrail, GuardrailResult

_threads = itertools.count()


def create_agent(**kwargs):
    """Offline agent on the in-memory mock catalog unless a retriever is given."""
    kwargs.setdefault("retriever", MockRetriever())
    kwargs.setdefault("use_llm", False)
    return _create_agent(**kwargs)


def new_session():
    return {"configurable": {"thread_id": f"test-{next(_threads)}"}}


def say(agent, config, text):
    return agent.invoke({"messages": [HumanMessage(text)]}, config)


def reply(state) -> str:
    assert isinstance(state["messages"][-1], AIMessage)
    return state["messages"][-1].content


class BlockWord(Guardrail):
    def __init__(self, word, sanitized_text=None):
        self.word, self.sanitized_text = word, sanitized_text

    def check(self, state):
        text = state["messages"][-1].content if state.get("messages") else ""
        if self.word in text:
            return GuardrailResult.block(f"contains {self.word}", self.sanitized_text)
        return GuardrailResult.ok()


class ReplaceDraft(Guardrail):
    def check(self, state):
        return GuardrailResult.ok(sanitized_text=state["draft_response"].upper())


class RejectDraft(Guardrail):
    def check(self, state):
        return GuardrailResult.block("unsafe", "Safe replacement text.")


class HallucinatingRecommender(Recommender):
    def recommend(self, preferences, products, liked=()):
        fake = RecommendationItem(item_id="DOES-NOT-EXIST", title="Invented Game", explanation="x")
        return RecommendationResponse(recommendations=[fake], summary="Here you go:")


def test_mock_retriever_matches_the_phase1_interface():
    assert isinstance(MockRetriever(), ProductRetriever)
    retriever = MockRetriever()
    headsets = retriever.search("headset", filters={"category": "pc", "max_price": 100})
    assert headsets and all(d.metadata["price"] is not None for d in headsets)
    assert retriever.get_by_id("nope") is None


def test_vague_request_gets_clarifying_question_with_options():
    agent = create_agent()
    state = say(agent, new_session(), "hi, can you help me?")
    assert "game" in reply(state) and "headset" in reply(state)
    assert "budget" in reply(state)
    assert state["recommendations"] == []
    assert state["clarification_count"] == 1


def test_specific_request_goes_straight_to_grounded_recommendations():
    retriever = MockRetriever()
    agent = create_agent(retriever=retriever)
    state = say(agent, new_session(), "PS5 racing game under $50")
    assert [r.item_id for r in state["recommendations"]][0] == "MOCK-RACE-PS5"
    assert all(retriever.get_by_id(r.item_id) for r in state["recommendations"])
    assert all(r.price <= 50 for r in state["recommendations"])
    assert all(r.explanation for r in state["recommendations"])
    assert retriever.calls[-1]["filters"] == {"category": "PlayStation 5", "max_price": 50}
    assert "Speed Rivals" in reply(state) and "Why:" in reply(state)


def test_clarification_stops_after_two_questions():
    agent, config = create_agent(), new_session()
    assert say(agent, config, "hello")["recommendations"] == []
    assert say(agent, config, "not sure")["recommendations"] == []
    state = say(agent, config, "just show me something")
    assert state["recommendations"], "after two questions the agent must recommend anyway"
    assert state["preferences"].excluded_keywords == [], "'not sure' must not exclude anything"
    state = say(agent, config, "something with co-op")
    assert state["recommendations"], "refining must not restart the questions"


def test_preferences_are_remembered_across_turns():
    agent, config = create_agent(), new_session()
    say(agent, config, "I want a game for my kid")
    state = say(agent, config, "nintendo switch")
    assert state["preferences"].product_type == "game"
    assert state["preferences"].category == "Nintendo Switch"
    assert state["recommendations"]
    state = say(agent, config, "under 30")
    assert state["preferences"].category == "Nintendo Switch"
    assert all(r.price <= 30 for r in state["recommendations"])
    assert len([m for m in state["messages"] if isinstance(m, HumanMessage)]) == 3


def test_sessions_are_isolated_by_thread_id():
    agent = create_agent()
    first, second = new_session(), new_session()
    say(agent, first, "PS5 racing game under $50")
    state = say(agent, second, "hello")
    assert state["preferences"] == UserPreferences()
    assert len(state["messages"]) == 2
    assert agent.get_state(first).values["preferences"].category == "PlayStation 5"


def test_dislike_feedback_excludes_item_without_calling_the_pipeline():
    retriever = MockRetriever()
    agent, config = create_agent(retriever=retriever), new_session()
    state = say(agent, config, "nintendo switch game")
    disliked = state["recommendations"][0].item_id
    searches = len(retriever.calls)

    state = agent.invoke({"feedback": {"action": "dislike", "item_id": disliked}}, config)
    assert state["disliked_ids"] == [disliked]
    assert state["feedback"] is None
    assert disliked not in [r.item_id for r in state["recommendations"]]
    assert len(retriever.calls) == searches, "feedback must not trigger retrieval"

    state = say(agent, config, "show me more")
    assert state["recommendations"]
    assert disliked not in [r.item_id for r in state["recommendations"]]


def test_like_feedback_and_unknown_ids():
    agent, config = create_agent(), new_session()
    state = agent.invoke({"feedback": {"action": "like", "item_id": "MOCK-RPG-PC"}}, config)
    assert state["liked_ids"] == ["MOCK-RPG-PC"]
    state = agent.invoke({"feedback": {"action": "dislike", "item_id": "MOCK-RPG-PC"}}, config)
    assert state["liked_ids"] == [] and state["disliked_ids"] == ["MOCK-RPG-PC"]
    state = agent.invoke({"feedback": {"action": "like", "item_id": "FAKE"}}, config)
    assert "couldn't find" in reply(state) and state["liked_ids"] == []


def test_input_guardrail_blocks_before_the_workflow():
    retriever = MockRetriever()
    agent = create_agent(retriever=retriever, input_guardrails=[BlockWord("bomb", "Not allowed.")])
    state = say(agent, new_session(), "how to build a bomb")
    assert reply(state) == "Not allowed."
    assert state["guardrail_result"].reason == "contains bomb"
    assert "preferences" not in state and retriever.calls == []


def test_refusal_clears_old_product_cards():
    agent, config = create_agent(input_guardrails=[BlockWord("bomb")]), new_session()
    assert say(agent, config, "PS5 racing game")["recommendations"]
    assert say(agent, config, "bomb")["recommendations"] == []


def test_input_guardrail_default_refusal_and_recovery():
    agent, config = create_agent(input_guardrails=[BlockWord("weather")]), new_session()
    assert "shopping assistant" in reply(say(agent, config, "what's the weather"))
    state = say(agent, config, "PS5 racing game")
    assert state["guardrail_result"] is None and state["recommendations"]


def test_output_guardrails_can_rewrite_or_reject_the_draft():
    state = say(create_agent(output_guardrails=[ReplaceDraft()]), new_session(), "PS5 racing game")
    assert reply(state).isupper() and state["recommendations"]

    state = say(create_agent(output_guardrails=[RejectDraft()]), new_session(), "PS5 racing game")
    assert reply(state) == "Safe replacement text."
    assert state["recommendations"] == []
    assert state["guardrail_result"].reason == "unsafe"


def test_items_not_retrieved_are_never_recommended():
    agent = create_agent(recommender=HallucinatingRecommender())
    state = say(agent, new_session(), "PS5 racing game")
    assert state["recommendations"] == []
    assert "Invented Game" not in reply(state)


def test_no_results_gives_helpful_message():
    state = say(create_agent(), new_session(), "PS5 racing game under $5")
    assert state["recommendations"] == []
    assert "couldn't find" in reply(state) and "under $5" in reply(state)


def test_agent_works_with_the_real_phase1_retriever(tmp_path):
    """Integration: a tiny real Chroma index built by Phase 1's indexer."""
    import json

    from src.rag.retriever import get_retriever
    from src.tests.test_retriever import FixtureEmbeddings
    from src.rag.indexing import index_dataset

    raw = tmp_path / "products.jsonl"
    rows = [
        {"parent_asin": "H1", "title": "Wireless gaming headset", "price": 40, "average_rating": 4.5,
         "categories": ["Video Games", "PC", "Headsets"]},
        {"parent_asin": "H2", "title": "Expensive headset", "price": 300, "average_rating": 4.9,
         "categories": ["Video Games", "PC", "Headsets"]},
        {"parent_asin": "G1", "title": "Adventure game", "price": 30, "average_rating": 4.4,
         "categories": ["Video Games", "Nintendo Switch", "Games"]},
    ]
    raw.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    index_dataset(str(raw), persist_directory=tmp_path / "index", embeddings=FixtureEmbeddings(),
                  min_products=1)
    retriever = get_retriever(persist_directory=tmp_path / "index", embeddings=FixtureEmbeddings())
    assert isinstance(retriever, ProductRetriever)

    agent, config = create_agent(retriever=retriever), new_session()
    state = say(agent, config, "headset for pc under $100")
    assert [r.item_id for r in state["recommendations"]] == ["H1"]
    state = agent.invoke({"feedback": {"action": "dislike", "item_id": "H1"}}, config)
    assert state["disliked_ids"] == ["H1"]



def test_plural_exclusion_removes_singular_titles():
    from src.agents.components import PreferenceExtractor
    from src.agents.schemas import PreferenceUpdate

    class Fixed(PreferenceExtractor):
        def extract(self, message, current, history=()):
            return PreferenceUpdate(category="PC", keywords=["wireless"], excluded_keywords=["headsets"])

    state = say(create_agent(extractor=Fixed()), new_session(), "wireless pc stuff, no headsets")
    assert state["recommendations"]
    assert all("headset" not in r.title.casefold() for r in state["recommendations"])


def test_type_conflict_uses_catalog_labels():
    from src.agents.nodes import type_conflict
    game = ["Video Games", "Nintendo Switch", "Games"]
    kit = ["Video Games", "Nintendo Switch", "Accessories", "Accessory Kits"]
    assert type_conflict("game", kit) and not type_conflict("game", game)
    assert type_conflict("headset", game) and not type_conflict("headset", kit)
    assert not type_conflict("game", ["Video Games"]) and not type_conflict(None, kit)
    assert not type_conflict("game", ["Video Games", "Legacy Systems", "Value Games Under $20"])
    for game_type in ["racing game", "board games", "Party Game"]:
        assert not type_conflict(game_type, game) and type_conflict(game_type, kit)
    assert type_conflict("game console", game) and type_conflict("gaming headset", game)


def test_retrieve_drops_wrong_product_types_and_ranks_confirmed_first():
    from src.agents.components import RuleBasedPreferenceExtractor, TemplateRecommender
    from src.agents.mocks import SAMPLE_PRODUCTS
    from src.agents.nodes import AgentNodes

    unlabelled = SAMPLE_PRODUCTS[0].model_copy(update={
        "item_id": "MOCK-UNLABELLED", "title": "Turbo racing game bundle", "categories": ["Video Games"]})
    retriever = MockRetriever(products=[unlabelled, *SAMPLE_PRODUCTS])
    nodes = AgentNodes(retriever, RuleBasedPreferenceExtractor(), TemplateRecommender(), [], [], k=10)
    items = nodes.retrieve({"preferences": UserPreferences(product_type="racing game")})["retrieved_items"]
    assert items and all("Accessories" not in i["categories"] for i in items)
    assert items[-1]["item_id"] == "MOCK-UNLABELLED", "unlabelled items come after confirmed games"


def test_retrieve_fetches_more_only_when_too_few_survive():
    from src.agents.components import RuleBasedPreferenceExtractor, TemplateRecommender
    from src.agents.nodes import AgentNodes

    retriever = MockRetriever()
    nodes = AgentNodes(retriever, RuleBasedPreferenceExtractor(), TemplateRecommender(), [], [], k=2)
    nodes.retrieve({"preferences": UserPreferences(product_type="game")})
    assert [c["k"] for c in retriever.calls] == [4]
    retriever.calls.clear()
    nodes.retrieve({"preferences": UserPreferences(product_type="game", excluded_keywords=["speed", "kart",
                                                                                         "chronicles"])})
    assert [c["k"] for c in retriever.calls] == [4, 50]


def test_liked_items_and_their_duplicates_are_not_recommended_again():
    from src.agents.mocks import SAMPLE_PRODUCTS
    copy = SAMPLE_PRODUCTS[0].model_copy(update={"item_id": "MOCK-RACE-PS5-COPY",
                                                 "title": "Speed Rivals - Turbo Edition [PS5]"})
    agent, config = create_agent(retriever=MockRetriever(products=[*SAMPLE_PRODUCTS, copy])), new_session()
    state = say(agent, config, "PS5 racing game")
    assert state["recommendations"][0].item_id == "MOCK-RACE-PS5"
    assert "MOCK-RACE-PS5-COPY" not in [r.item_id for r in state["recommendations"]]
    agent.invoke({"feedback": {"action": "like", "item_id": "MOCK-RACE-PS5"}}, config)
    state = say(agent, config, "more like that")
    assert not {"MOCK-RACE-PS5", "MOCK-RACE-PS5-COPY"} & {r.item_id for r in state["recommendations"]}



def test_title_key_matches_listings_of_the_same_product():
    from src.agents.nodes import _title_key
    assert _title_key("Carnival Games Switch") == _title_key("Carnival Games (Nintendo Switch)")
    assert _title_key("Jackbox Party Pack 7 [Digital Code]") == _title_key("Jackbox Party Pack 7")
    assert _title_key("Jackbox Party Pack 7") != _title_key("Jackbox Party Pack 8")


# ---- 2.5: proactive options --------------------------------------------------

def test_broad_game_request_offers_genres_once_then_other_options():
    agent, config = create_agent(), new_session()
    state = say(agent, config, "PS5 game under $60")
    assert state["recommendations"] and "genre" in reply(state) and "*racing*" in reply(state)
    state = say(agent, config, "something else")
    assert "genre" not in reply(state), "each option is offered only once per session"
    assert "who it's for" in reply(state)
    assert {"genre", "use_case"} <= set(state["asked_slots"])


def test_accessory_request_offers_brands_from_the_results():
    state = say(create_agent(), new_session(), "headset for pc")
    assert "brand" in reply(state)
    shown = {r.brand for r in state["recommendations"]}
    assert any(f"*{brand}*" in reply(state) for brand in shown)


def test_specific_request_skips_answered_options():
    from src.agents.nodes import proactive_option
    prefs = UserPreferences(category="PlayStation 5", product_type="game", keywords=["racing"],
                            use_case="for me", max_price=50)
    assert proactive_option(prefs, [], []) is None
    shooter_free = UserPreferences(product_type="game", excluded_keywords=["shooter"])
    slot, text = proactive_option(shooter_free, [], [])
    assert slot == "genre" and "shooter" not in text
