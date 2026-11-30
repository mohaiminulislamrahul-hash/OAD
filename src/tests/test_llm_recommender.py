"""Step 2.6: LLM recommender and real defaults of create_agent (fake LLM, no API calls)."""

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from src.agents import create_agent
from src.agents.llm_recommender import LLMRecommender, Pick, RecommendationPicks, format_candidate
from src.agents.mocks import SAMPLE_PRODUCTS, MockRetriever
from src.agents.schemas import PreferenceUpdate, UserPreferences
from src.utils import config

PRODUCTS = [product.model_dump() for product in SAMPLE_PRODUCTS[:5]]


class FakeLLM:
    """Stands in for ChatOpenAI: answers per output schema from queues, records prompts."""

    def __init__(self, **queues):
        self.queues = {name: list(outputs) for name, outputs in queues.items()}
        self.prompts = []

    def with_structured_output(self, schema, **kwargs):
        def answer(prompt_value):
            self.prompts.append((schema.__name__, prompt_value.to_string()))
            output = self.queues[schema.__name__].pop(0)
            if isinstance(output, Exception):
                raise output
            return output
        return RunnableLambda(answer)


def picks(*refs, summary="My picks:"):
    return RecommendationPicks(summary=summary, picks=[Pick(ref=r, explanation=f"reason {r}") for r in refs])


# ---- recommender -------------------------------------------------------------

def test_cards_come_from_the_catalog_in_llm_order():
    recommender = LLMRecommender(FakeLLM(RecommendationPicks=[picks(3, 1)]))
    response = recommender.recommend(UserPreferences(product_type="game"), PRODUCTS)
    assert [r.item_id for r in response.recommendations] == [PRODUCTS[2]["item_id"], PRODUCTS[0]["item_id"]]
    first = response.recommendations[0]
    assert (first.title, first.price, first.average_rating) == (
        PRODUCTS[2]["title"], PRODUCTS[2]["price"], PRODUCTS[2]["average_rating"])
    assert first.explanation == "reason 3" and response.summary == "My picks:"


def test_invalid_and_duplicate_refs_are_dropped_and_capped():
    recommender = LLMRecommender(FakeLLM(RecommendationPicks=[picks(0, 2, 2, 99, 4, 5, 1)]))
    response = recommender.recommend(UserPreferences(), PRODUCTS)
    assert [r.item_id for r in response.recommendations] == [PRODUCTS[i]["item_id"] for i in (1, 3, 4)]
    assert recommender.fallback_calls == 0


@pytest.mark.parametrize("output", [picks(), picks(42), TimeoutError("LLMDuckt timeout"), {"picks": "x"}])
def test_failures_fall_back_to_template(output):
    recommender = LLMRecommender(FakeLLM(RecommendationPicks=[output]))
    response = recommender.recommend(UserPreferences(product_type="game"), PRODUCTS)
    assert len(response.recommendations) == 3
    assert all(r.explanation for r in response.recommendations)
    assert recommender.fallback_calls == 1


def test_prompt_contains_candidates_preferences_and_likes():
    llm = FakeLLM(RecommendationPicks=[picks(1)])
    LLMRecommender(llm).recommend(UserPreferences(category="PC", max_price=80), PRODUCTS,
                                  liked=["Some liked game"])
    prompt = llm.prompts[0][1]
    assert "[1] " + PRODUCTS[0]["title"] in prompt and "[5] " + PRODUCTS[4]["title"] in prompt
    assert '"max_price":80.0' in prompt and "Some liked game" in prompt
    assert "Video Games" not in prompt.split("Candidates:")[1]


def test_candidate_without_price_or_rating_says_unknown():
    text = format_candidate(1, {"item_id": "X", "title": "Mystery item", "price": None,
                                "average_rating": None, "categories": ["Video Games"]})
    assert "price: unknown" in text and "rating: unknown" in text


# ---- agent wiring --------------------------------------------------------------

def test_agent_passes_liked_titles_to_recommender():
    llm = FakeLLM(RecommendationPicks=[picks(1), picks(1)])
    retriever = MockRetriever()
    agent = create_agent(retriever=retriever, recommender=LLMRecommender(llm), use_llm=False)
    session = {"configurable": {"thread_id": "rec-1"}}
    state = agent.invoke({"messages": [HumanMessage("PS5 racing game")]}, session)
    liked = state["recommendations"][0]
    agent.invoke({"feedback": {"action": "like", "item_id": liked.item_id}}, session)
    agent.invoke({"messages": [HumanMessage("something similar")]}, session)
    assert liked.title in llm.prompts[1][1]


def test_default_agent_uses_real_retriever_and_llm_when_key_is_set(monkeypatch):
    from src.rag import retriever as retriever_module
    from src.utils import llm as llm_module

    fake = FakeLLM(PreferenceUpdate=[PreferenceUpdate(category="PlayStation 5", product_type="game",
                                                      keywords=["racing"])],
                   RecommendationPicks=[picks(1)])
    monkeypatch.setattr(retriever_module, "get_retriever", lambda k=5: MockRetriever())
    monkeypatch.setattr(config, "LLMDUCKT_API_KEY", "test-key")
    monkeypatch.setattr(llm_module, "get_llm", lambda: fake)
    state = create_agent().invoke({"messages": [HumanMessage("ps5 racing game")]},
                                  {"configurable": {"thread_id": "default-1"}})
    assert [name for name, _ in fake.prompts] == ["PreferenceUpdate", "RecommendationPicks"]
    assert state["recommendations"][0].explanation == "reason 1"


def test_default_agent_runs_offline_without_key(monkeypatch):
    from src.rag import retriever as retriever_module
    monkeypatch.setattr(retriever_module, "get_retriever", lambda k=5: MockRetriever())
    state = create_agent().invoke({"messages": [HumanMessage("PS5 racing game under $50")]},
                                  {"configurable": {"thread_id": "offline-1"}})
    assert state["recommendations"][0].item_id == "MOCK-RACE-PS5"
    with pytest.raises(Exception, match="LLMDUCKT_API_KEY"):
        create_agent(use_llm=True)


def test_missing_index_fails_clearly(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_STORE_PATH", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="indexing"):
        create_agent(use_llm=False)
