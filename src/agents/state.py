"""Agent state: everything the graph remembers per session (thread_id).

The state is saved by the checkpointer (MemorySaver) after every step, keyed
by ``thread_id``, so preferences, feedback and history survive across turns
and different sessions stay isolated.

How callers (CLI / UI) talk to the graph - always via ``agent.invoke``:

    agent.invoke({"messages": [HumanMessage("cheap PS5 racing game")]}, config)
    agent.invoke({"feedback": {"action": "dislike", "item_id": "B0..."}}, config)

with ``config = {"configurable": {"thread_id": session_id}}``.
After a turn, show ``state["messages"][-1]`` (the agent's reply) and render
``state["recommendations"]`` as product cards.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from src.agents.schemas import Feedback, RecommendationItem, UserPreferences
from src.guardrails.base import GuardrailResult

Slot = Literal["product_type", "category"]  # preferences we may ask for
# asked_slots may additionally contain the optional, once-per-session offers
# "budget", "genre", "brand" and "use_case" (proactive options, never required)


class AgentState(TypedDict, total=False):
    # Conversation history (turn history). add_messages appends instead of overwriting.
    messages: Annotated[list[AnyMessage], add_messages]

    # Input-only: a like/dislike click. Cleared by apply_feedback after use.
    feedback: Feedback | None

    # Preferences accumulated over the whole session.
    preferences: UserPreferences
    liked_ids: list[str]
    disliked_ids: list[str]

    # Clarification bookkeeping (avoid asking the same thing twice / forever).
    asked_slots: list[str]
    clarification_count: int

    # Retrieval and recommendation results of the latest request.
    retrieved_items: list[dict[str, Any]]
    recommendations: list[RecommendationItem]

    # Text produced by clarify/recommend, checked by output guardrails before
    # it becomes the visible AI message.
    draft_response: str

    # Result of the last failing guardrail (None when everything passed).
    guardrail_result: GuardrailResult | None
