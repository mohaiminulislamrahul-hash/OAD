"""Builds the single-agent LangGraph state machine.

    START ─┬─ feedback ──────────────► apply_feedback ──► END
           └─ message ──► input_guardrail ─┬─ blocked ──► refuse ──► END
                                           └─ ok ──► extract_preferences
                                                       ├─ vague ──► clarify ──────────┐
                                                       └─ specific ─► retrieve ─► recommend ─┤
                                                                                      ▼
                                                                            output_guardrail ──► END

Pattern: one agent whose control flow is a fixed state graph with
deterministic routing (code decides when to clarify / retrieve). Only the
pluggable components (extractor, recommender, guardrails) may use an LLM.
"""

from __future__ import annotations

import logging
from typing import Literal, Sequence

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph

from src.agents.components import (
    PreferenceExtractor,
    ProductRetriever,
    Recommender,
    RuleBasedPreferenceExtractor,
    TemplateRecommender,
)
from src.agents.nodes import MAX_CLARIFICATIONS, AgentNodes, missing_slot
from src.agents.schemas import UserPreferences
from src.agents.state import AgentState
from src.guardrails.base import Guardrail

logger = logging.getLogger(__name__)


# Our own Pydantic types stored in the state; the checkpointer only restores
# explicitly allowed classes (LangGraph's protection against unsafe deserialization).
CHECKPOINT_TYPES = [
    ("src.agents.schemas", "UserPreferences"),
    ("src.agents.schemas", "Feedback"),
    ("src.agents.schemas", "RecommendationItem"),
    ("src.guardrails.base", "GuardrailResult"),
]


def default_checkpointer() -> MemorySaver:
    """In-memory session store (one history per thread_id), lost on restart."""
    return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))


def route_entry(state: AgentState) -> Literal["apply_feedback", "input_guardrail"]:
    return "apply_feedback" if state.get("feedback") else "input_guardrail"


def route_after_input_guardrail(state: AgentState) -> Literal["refuse", "extract_preferences"]:
    result = state.get("guardrail_result")
    return "refuse" if result is not None and not result.passed else "extract_preferences"


def route_after_extraction(state: AgentState) -> Literal["clarify", "retrieve"]:
    preferences = state.get("preferences") or UserPreferences()
    if (state.get("clarification_count", 0) < MAX_CLARIFICATIONS
            and missing_slot(preferences, state.get("asked_slots", [])) is not None):
        return "clarify"
    return "retrieve"


def create_agent(
    retriever: ProductRetriever | None = None,
    extractor: PreferenceExtractor | None = None,
    recommender: Recommender | None = None,
    input_guardrails: Sequence[Guardrail] | None = None,
    output_guardrails: Sequence[Guardrail] | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    k: int = 8,
    use_llm: bool | None = None,
):
    """Construct and compile the recommender graph.

    Every dependency is injectable; anything not passed gets the real default:

    - ``retriever``: Phase 1's ``get_retriever()`` on the local index (raises
      ``FileNotFoundError`` if ``python -m src.rag.indexing`` was not run).
    - ``extractor`` / ``recommender``: the LLM versions when an LLMDuckt key
      is configured (``use_llm=None``, the default), else the offline
      rule-based extractor and template recommender. ``use_llm=False``
      forces offline mode; ``True`` requires a key.
    - guardrails: Phase 3 deterministic input/output checks (injectable).
    - ``k``: number of retrieved candidates the recommender chooses from.
    """
    if retriever is None:
        from src.rag.retriever import get_retriever
        retriever = get_retriever(k=k)
    if extractor is None or recommender is None:
        llm = _default_llm(use_llm)
        if extractor is None:
            if llm is not None:
                from src.agents.llm_extractor import LLMPreferenceExtractor
                extractor = LLMPreferenceExtractor(llm)
            else:
                extractor = RuleBasedPreferenceExtractor()
        if recommender is None:
            if llm is not None:
                from src.agents.llm_recommender import LLMRecommender
                recommender = LLMRecommender(llm)
            else:
                recommender = TemplateRecommender()
    # Import lazily to keep the graph and guardrails modules independently
    # importable (output checks depend on the existing recommendation schemas).
    if input_guardrails is None:
        from src.guardrails.input_guardrails import default_input_guardrails
        input_guardrails = default_input_guardrails()
    if output_guardrails is None:
        from src.guardrails.output_guardrails import default_output_guardrails
        output_guardrails = default_output_guardrails(retriever)

    nodes = AgentNodes(
        retriever=retriever,
        extractor=extractor,
        recommender=recommender,
        input_guardrails=input_guardrails,
        output_guardrails=output_guardrails,
        k=k,
    )

    builder = StateGraph(AgentState)
    builder.add_node("apply_feedback", nodes.apply_feedback)
    builder.add_node("input_guardrail", nodes.input_guardrail)
    builder.add_node("refuse", nodes.refuse)
    builder.add_node("extract_preferences", nodes.extract_preferences)
    builder.add_node("clarify", nodes.clarify)
    builder.add_node("retrieve", nodes.retrieve)
    builder.add_node("recommend", nodes.recommend)
    builder.add_node("output_guardrail", nodes.output_guardrail)

    builder.add_conditional_edges(START, route_entry)
    builder.add_edge("apply_feedback", END)
    builder.add_conditional_edges("input_guardrail", route_after_input_guardrail)
    builder.add_edge("refuse", END)
    builder.add_conditional_edges("extract_preferences", route_after_extraction)
    builder.add_edge("clarify", "output_guardrail")
    builder.add_edge("retrieve", "recommend")
    builder.add_edge("recommend", "output_guardrail")
    builder.add_edge("output_guardrail", END)

    return builder.compile(checkpointer=checkpointer if checkpointer is not None else default_checkpointer())


def _default_llm(use_llm: bool | None):
    if use_llm is False:
        return None
    from src.utils.llm import LLMNotConfiguredError, get_llm
    try:
        return get_llm()
    except LLMNotConfiguredError as error:
        if use_llm:
            raise
        logger.warning("LLM not configured (%s): running offline with the "
                       "rule-based extractor and template recommender.", error)
        return None
