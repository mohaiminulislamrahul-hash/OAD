# System Description

Conversational shopping recommender for video games and gaming accessories
(Amazon Reviews 2023 / `Video_Games`, 137,260 products). The requirements are listed in
the [Requirements Specification](requirements_specification.md); setup and run
instructions are in the [README](../README.md).

> Status: Phase 1 (catalog/RAG) and Phase 2 (agent core) are implemented. Sections 6 and 7
> are completed by the Phase 3 (guardrails) and Phase 4 (UI) owners.

## 1. Overview

The user chats in natural language ("a game for my kid", "switch, under 40", "cheaper").
The agent:

1. understands and **remembers preferences** across turns (platform, product type,
   budget, rating, brand, use case, wanted and excluded features);
2. **asks targeted clarifying questions** when a request is too vague, and offers options
   (e.g. a budget range) instead of waiting for a perfect query;
3. **searches the real catalog** (RAG) with the user's hard filters;
4. lets an LLM **pick and explain** the best candidates, while every product detail shown
   comes from the catalog;
5. learns from **like/dislike feedback** and refinements during the session.

```text
                ┌──────────────────────── Agent (LangGraph state graph) ───────────────────────┐
User ── UI ───► │ input guardrails ─► preference extraction ─► clarify │ retrieve ─► recommend │
 (Phase 4)      │  (Phase 3)              (LLM, 1 call)                 │  (RAG)     (LLM, 1 call)│
                │                                     output guardrails (Phase 3) ◄────────────┘ │
                └─────────────────────────────────────────┬────────────────────────────────────┘
                     MemorySaver (state per thread_id)     │ search / get_by_id
                                                  Catalog: Chroma vectors + SQLite (Phase 1)
```

| Package | Responsibility |
|---|---|
| `src/rag` | Catalog cleaning, chunking, embeddings, Chroma index, `CatalogRetriever` (Phase 1) |
| `src/agents` | State, schemas, graph, nodes, pluggable components, prompts, CLI (Phase 2) |
| `src/guardrails` | `Guardrail` interface + input/output guardrails (Phase 3) |
| `src/ui` | User interface (Phase 4) |
| `src/utils` | Configuration (`.env`) and the LLM factory |

## 2. Main features

| Feature | How it works | Req. |
|---|---|---|
| Grounded search | Semantic search over 235k chunks (local MiniLM embeddings, Chroma HNSW); price, rating and platform filters are enforced exactly | 1.5, 1.6 |
| Preference understanding | One structured-output LLM call per message returns only what *this* message says (`PreferenceUpdate`); code merges it into the session preferences | 2.1, 2.2 |
| Clarifying questions | If product type or platform is unknown, the agent asks (max. 2 questions in a row) with example options and offers a budget once; "not sure" is respected and the agent recommends anyway | 2.1 |
| Proactive options | A broad request still gets results right away, followed by one tailored option: genres for games, brands for accessories (taken from the retrieved products), "gift? for whom?", or a budget. Each option is offered once per session | 2.1 |
| Refinement | "cheaper" (−30 %), "no shooters", "switch to PC", "no budget" change the stored preferences | 2.1 |
| Feedback | Like/dislike by item ID: disliked items never come back, liked items are not repeated and steer the next picks | 2.2 |
| Explanations | The LLM chooses up to 3 of 8 candidates **by number** and explains each from the given product facts; title, price, rating, brand, description are copied from the catalog | 2.3, 4.1 |
| Grounding checks | Only retrieved items can be recommended; Phase 3 verifies output further | 2.3, 3.2 |
| Session memory | `MemorySaver` checkpointer, one state per `thread_id`; sessions are isolated | 2.2 |
| Robustness | Every LLM failure falls back to rule-based/template components; without an API key the whole system runs offline | – |
| Terminal app | `python -m src.agents.cli` with `/like N`, `/dislike N`, `/prefs`, `/new` | handoff |

## 3. Agent pattern: single agent with a deterministic state graph

The lecture presents **ReAct** (the LLM repeatedly reasons, calls tools and observes),
**Router** (dispatch to one specialist agent) and **Supervisor** (an orchestrator calling
several agents). We chose **one agent whose control flow is a fixed LangGraph state
graph**: code decides *when* to clarify, search or recommend; the LLM is used inside two
well-defined steps (preference extraction, recommendation).

| | Our design | ReAct | Router / Supervisor (multi-agent) |
|---|---|---|---|
| LLM prompts per turn | fixed: 2 (1 for a question) | variable, often 3-6 | one per agent, plus coordination |
| Predictability / testability | every path is a graph edge; tested offline with mocks | depends on the LLM's tool choices | interaction between agents adds failure modes |
| Guardrail hook points | fixed nodes before and after the workflow | must wrap every tool call | per agent |
| Flexibility | lower: new behaviour needs a new node or edge | high | high |

**Why.** The task is one domain with one workflow (understand → clarify → search →
explain), so separate specialist agents would mostly pass the same state around. The
1,000-prompt monthly quota per student favours a fixed, small number of LLM calls. Fixed
nodes give Phase 3 clear places for guardrails, and Phase 4 a single `invoke` entry point.
The lecture's analysis of multi-agent failures (Cemri et al., 2025: inter-agent
misalignment, lost context, unchecked termination) does not apply to a single graph. The
price is less autonomy, e.g. the agent does not decide by itself to search a second
time. We accept this for a shopping assistant, where predictable behaviour is
more important.

### 3.1 State graph

```mermaid
flowchart TD
    START((start)) -->|feedback| apply_feedback --> END1((end))
    START -->|message| input_guardrail
    input_guardrail -->|blocked| refuse --> END2((end))
    input_guardrail -->|ok| extract_preferences
    extract_preferences -->|"vague and < 2 questions"| clarify --> output_guardrail
    extract_preferences -->|specific enough| retrieve --> recommend --> output_guardrail
    output_guardrail --> END3((end))
```

Routing functions (`route_entry`, `route_after_input_guardrail`, `route_after_extraction`
in `src/agents/graph.py`) are pure functions of the state. "Specific enough" means the
product type (or concrete wishes) **and** the platform are known, or the user was already
asked about them.

### 3.2 Session state (`AgentState`)

| Field | Content |
|---|---|
| `messages` | Conversation history (appended by LangGraph's `add_messages` reducer) |
| `preferences` | `UserPreferences`: category (exact catalog platform label), product_type, use_case, keywords, excluded_keywords, brand, min/max price, min rating |
| `liked_ids`, `disliked_ids` | Feedback by catalog item ID |
| `asked_slots`, `clarification_count` | Which questions were asked (never repeated), questions in a row |
| `retrieved_items` | Candidates of the current turn (catalog metadata) |
| `recommendations` | `RecommendationItem` list shown as cards |
| `feedback`, `draft_response`, `guardrail_result` | Per-turn transport between nodes |

The UI sends either `{"messages": [HumanMessage(text)]}` or
`{"feedback": {"action": "like" | "dislike", "item_id": ...}}` with
`config={"configurable": {"thread_id": session_id}}`.

### 3.3 One turn, step by step

Example: the state contains *Nintendo Switch, game, for my kid, under $40*; the user
writes "cheaper, and no shooters".

1. **input_guardrail** – all input guardrails pass (Phase 3).
2. **extract_preferences** – the LLM returns `{max_price: 28, excluded_keywords: ["shooters"]}`.
   Code checks the result (exact platform label, valid price range) and merges it: other
   preferences stay. The rule-based extractor is used if the LLM call fails.
3. **route** – product type and platform are known, so → retrieve.
4. **retrieve** – query "game for my kid" with filters `category=Nintendo Switch,
   max_price=28`. It removes disliked/liked items, titles containing "shooter(s)",
   duplicate listings, and items whose catalog labels contradict the product type
   (accessories, although a *game* was asked for). It fetches more candidates only if
   too few remain. Result: 8 candidates.
5. **recommend** – the LLM receives the preferences, liked titles and the 8 numbered
   candidates, and returns e.g. `[{ref: 3, explanation}, {ref: 1, ...}]`. Code builds the
   cards from the catalog records and keeps only retrieved items.
6. **output_guardrail** – output guardrails check the draft (Phase 3); the reply is added
   to `messages`, the state is checkpointed under the `thread_id`.

## 4. Design patterns and principles

| Pattern | Where | Why |
|---|---|---|
| **State machine** (LangGraph `StateGraph`) | `graph.py`, `nodes.py` | The conversation is a set of steps with explicit transitions; routing is visible, testable and gives fixed hook points |
| **Strategy** | `PreferenceExtractor` (rule-based / LLM), `Recommender` (template / LLM), `Guardrail` | Exchange the algorithm without touching the graph; offline tests and a quota-free mode use the rule-based strategies |
| **Dependency Injection** + **Factory** | `create_agent(...)` assembles all parts (composition root); `get_llm()`, `get_retriever()`, `from_config()` | Real components by default, test doubles in tests, the same graph code in both cases |
| **Chain of Responsibility** | Guardrail lists in `input_guardrail` / `output_guardrail` | Guardrails run in order, the first failure stops the chain; Phase 3 adds checks without changing the agent |
| **Null Object** | `PassThroughGuardrail` | The graph always has guardrail nodes, even before Phase 3 delivers real ones |
| **Adapter via Protocol** | `ProductRetriever` (`search`, `get_by_id`) | Phase 1's `CatalogRetriever` and the in-memory `MockRetriever` are used interchangeably (structural typing) |
| **Fallback by composition** | `LLMPreferenceExtractor` / `LLMRecommender` hold a rule-based strategy | An LLM timeout, quota error or invalid output degrades quality instead of breaking the chat |
| **Memento** | LangGraph `MemorySaver` checkpoints per `thread_id` | The session state is saved after each step and restored for the next turn, without the nodes knowing about storage |
| **Data Transfer Objects** | Pydantic `UserPreferences`, `PreferenceUpdate`, `RecommendationItem`, `GuardrailResult` | Validated contracts between LLM, agent, guardrails and UI; also the LLM's structured-output schemas |

**SOLID.**
- *Single responsibility*: nodes only orchestrate, components contain the logic, prompts
  live in `prompts.py`.
- *Open/closed*: new guardrails or recommenders are added without editing the graph.
- *Liskov substitution*: any `Recommender` must only return given products. The node also
  enforces this, so a faulty implementation cannot break grounding.
- *Interface segregation*: the retriever protocol has two methods only.
- *Dependency inversion*: `AgentNodes` depends on the abstractions, never on Chroma or
  OpenAI classes.

## 5. Data grounding and LLM usage

- **Catalog (Phase 1).** 137,260 cleaned products, 220-token chunks, local
  `all-MiniLM-L6-v2` embeddings in Chroma and full records in SQLite. Filtered search
  pre-fetches the nearest chunks via the ANN index and filters exactly in Python, with an
  exact Chroma-filtered fallback (typically 0.2-2 s).
- **Hallucination barriers in Phase 2.**
  1. Platform names are mapped to 27 verified catalog labels in code; unknown platforms
     become search keywords.
  2. The LLM selects candidates by number only.
  3. All card fields are copied from the catalog.
  4. The recommend node drops any item that was not retrieved.
  5. The prompts tell the LLM to use only given facts and to treat product and user text
     as data, not instructions.
- **Code-side checks of LLM output.** The rule-based extractor fills key fields the LLM
  missed (the LLM's values win). "Cheaper" is a fixed rule (−30 %). Removing preferences
  needs explicit wording. Malformed values (e.g. `"None"` strings) are repaired.
  Together these keep weaker local models usable.
- **LLM providers.** Selected with `LLM_PROVIDER` in `.env`; both use the same
  `ChatOpenAI` client, so the agent does not know which one it talks to:
  - LLMDuckt (default);
  - a local Ollama model (e.g. `qwen3.5:9b`) via its OpenAI-compatible API, with no
    quota but slower: about 20-25 s per recommendation turn on a laptop.
- **LLM.** `azure/gpt-5-mini` via LLMDuckt (OpenAI-compatible) with
  `reasoning_effort=low`, which cuts a call from about 8 s to about 1 s. Measured live: a
  recommendation turn takes about 3-7 s, a question about 2 s.
- **Testing.** Over 150 automated tests run with mocks and never call the LLM (an autouse
  fixture removes the API key). Live behaviour was checked manually on the full index.

**Known limitations.**
- Clarifying questions and options are fixed texts (no LLM-generated questions).
- The template fallback ignores likes.
- Sessions live in memory, which is enough because long-term profiles are out of scope.
- Searches with very narrow filters can take about 5 s because of the exact fallback.
- About 70 % of VR products carry no game/hardware label, so the type check cannot filter
  them.

## 6. Guardrails (Phase 3)

*To be completed by the Phase 3 owner.* Interface: `Guardrail.check(state) ->
GuardrailResult(passed, reason, sanitized_text)` (`src/guardrails/base.py`), passed to
`create_agent(input_guardrails=[...], output_guardrails=[...])`.

## 7. User interface (Phase 4)

*To be completed by the Phase 4 owner.* The UI creates the agent once with
`create_agent()` and calls `invoke` per user action (see README, "For Phase 4").
