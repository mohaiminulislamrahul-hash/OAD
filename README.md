# OAD 2026 - Assignment 2: Agentic Recommender System

For complete assignment requirements, grading criteria, and deliverables, please refer to the assignment specification in `OAD_Assignment_2_2026.pdf`.

---

## Datasets & Domains

Select one of the supported domains:
- **Movie Recommender**: [MovieLens Dataset](https://grouplens.org/datasets/movielens/)
- **Recipe Recommender**: [Recipe Dataset](https://www.kaggle.com/datasets/thedevastator/better-recipes-for-a-better-life)
- **Shopping Recommender**: [Amazon Reviews Dataset](https://amazon-reviews-2023.github.io)

You may enrich the dataset with any additional data (e.g., using external APIs like [TMDB](https://developer.themoviedb.org/) or generating images) to enhance recommendations and provide more context. Place raw dataset files in `data/raw/`.

---

## Project Structure

> **Note:** The directory and file structure below is provided as an initial guide. You are free to change, rename, extend, or reorganize everything (classes, files, modules, graphs, and UI) to best fit your group's architecture and design.

```text
oad-ws26-a2-018/
├── .env.example               # Configuration template; .env stays local
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and Phase 1 handoff
├── data/
│   ├── raw/                   # Downloaded Amazon metadata (local)
│   ├── models/                # Downloaded embedding model cache (generated)
│   └── vectorstore/           # Chroma, catalog.sqlite3, manifest.json (generated)
├── docs/
│   ├── requirements_specification.md
│   ├── system_description.md  # Design overview, agent pattern, design patterns
│   └── phase1_verification.json # Recorded Hugging Face verification results
└── src/
    ├── agents/                # Phase 2 agent: graph, nodes, state, LLM components, CLI
    ├── guardrails/            # Input/output guardrail stubs for Phase 3
    ├── rag/
    │   ├── catalog.py         # Product schema and data cleaning
    │   ├── embeddings.py      # Local MiniLM embeddings and token splitter
    │   ├── indexing.py        # Raw data -> persistent catalog and vector index
    │   └── retriever.py       # Semantic search, filters, exact ID lookup
    ├── tests/                 # Catalog, indexing, retrieval and starter tests
    ├── ui/                    # UI placeholder for Phase 4
    └── utils/
        └── config.py          # Paths, embedding and API settings
```

---

## Getting Started

### Prerequisites
- Python 3.10+
- Access to an LLM endpoint (LLMDuckt API key from TeachCenter, or OpenAI API)

### Installation
1. **Create and activate a virtual environment**:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Copy `.env.example` to `.env` and fill in your API credentials:
   ```bash
   cp .env.example .env
   ```

4. **Prepare Dataset**:
   Place your chosen domain dataset in `data/raw/`.

---

## Running the Application

### 1. Run Tests
```bash
pytest
```

### 2. Ingest & Index Data
```bash
python -m src.rag.indexing
```

### 3. Launch the Application
Terminal chat (Phase 2; needs the index from step 2 and `LLMDUCKT_API_KEY` in `.env`):
```bash
python -m src.agents.cli            # add --offline to run without LLM (uses no prompts)
```
The graphical UI (`python -m src.ui.app`) follows in Phase 4.

---

# Phase 1 Handoff: Foundation and Data Grounding

See the [Requirements Specification](docs/requirements_specification.md) for the project requirements.

## Implemented by Flo

- **Catalog:** Amazon Reviews 2023 / `Video_Games` item metadata (McAuley Lab).
  Cleaning removes HTML, normalizes missing values, rejects unusable IDs/titles,
  and deduplicates products while preserving the original `parent_asin` as `item_id`.
- **RAG pipeline:** 220-token chunks with 24-token overlap, local
  `all-MiniLM-L6-v2` through LangChain `HuggingFaceEmbeddings`, 384-dimensional
  normalized vectors, and persistent Chroma storage. Maintained LangChain
  integrations keep the implementation small and explainable.
- **Retriever:** semantic search, price/rating/category filters, and exact
  `get_by_id` lookup. Full product metadata is stored separately in SQLite.
- **Filtered search strategy:** Chroma's built-in metadata filtering scans all
  235k chunks (5-17 s per query), too slow for a conversation. Filtered searches
  therefore first fetch the 1,000 (then 4,000) nearest chunks *without* filters
  via the approximate nearest neighbour (ANN/HNSW) index and apply the filters
  exactly in Python. Only if too few products survive (very narrow filters) does
  the exact Chroma-filtered search run as a fallback. Typical filtered queries
  now take 0.2-1 s; results matched the exact filtered search in 8 of 9 test
  queries (the ninth differed only in a near-tie, due to ANN approximation).
  Filters are always enforced exactly.
- **Recorded full build:** 137,260 products and 235,473 chunks; previous checks
  are documented in [the verification report](docs/phase1_verification.json).

## Run locally

Use **Python 3.12** for the environment in Getting Started above (tested version;
indexing requires Python 3.11+). Local indexing and search require no LLM API key.
Run these commands from the repository root with the environment activated:

```bash
export EMBEDDING_PROVIDER=local
mkdir -p data/raw
# Download once; keep the file compressed.
curl --fail --location --output data/raw/meta_Video_Games.jsonl.gz \
  https://mcauleylab.ucsd.edu/public_datasets/data/amazon_2023/raw/meta_categories/meta_Video_Games.jsonl.gz

python -m pytest -q
# Build once; skip this if data/vectorstore/ already contains a complete index.
python -m src.rag.indexing
python -m src.rag.retriever --query "mechanical gaming keyboard" \
  --category PC --max-price 100 --min-rating 4 --k 3
```

Raw data, model weights, and the index are excluded from Git, so a fresh checkout
needs its own local build. The model downloads on first use and then runs locally.
The indexer refuses a nonempty output directory; use a different
`--persist-directory` for a new build. Indexing and retrieval must use the same
embedding model/settings. The generic UI command above belongs to a later phase;
Phase 1 is usable through the retriever CLI and Python interface below.

## Integration for Phase 2

Initialize the retriever once and reuse it in the agent's retrieval node/tool:

```python
from src.rag.retriever import get_retriever

retriever = get_retriever(k=5)
hits = retriever.search(
    "gaming headset with microphone",
    filters={"max_price": 100, "min_rating": 4, "category": "PC"},
)
product = retriever.get_by_id(hits[0].metadata["item_id"]) if hits else None
# LangChain Runnable interface: retriever.invoke("gaming headset with microphone")
```

`search(query, filters=None, k=None)` returns `list[Document]` with distinct
products; `get_by_id(item_id)` returns `Document | None`. No matches return `[]`.
Supported filters are `min_price`, `max_price`, `min_rating`, and `category`
(an exact existing category label, case-insensitive). Unknown prices/ratings do
not satisfy the corresponding numeric filters. Keep product IDs with candidates
so later output guardrails can verify them.

The fixed `Document.metadata` schema is defined by `Product` in
[src/rag/catalog.py](src/rag/catalog.py):

| Fields | Type |
|---|---|
| `item_id`, `title`, `description`, `currency`, `source` | `str` |
| `features`, `categories`, `review_snippets` | `list[str]` |
| `price`, `average_rating` | `float` or `None` |
| `rating_number` | `int` or `None` |
| `brand`, `image_url` | `str` or `None` |

Missing descriptions are `""`, missing lists are `[]`; reviews are not ingested (yet...),
so `review_snippets` is empty.
Search `page_content` contains the matching chunk; metadata contains all canonical
product fields. `get_by_id` also returns the complete assembled product text.
Similarity selects related candidates; the agent must check concrete user needs.

# Phase 2 Handoff: Agent Core and Preference Learning

Single agent implemented as a LangGraph state machine with deterministic routing
(`src/agents/graph.py`). Design, features and design patterns (with reasons) are
described in the [System Description](docs/system_description.md).

**Run it:** `python -m src.agents.cli` (or `--offline`). Commands: `/like N`,
`/dislike N`, `/prefs`, `/new`, `/help`, `/quit`. A recommendation turn uses 2 LLM
prompts, a clarifying question 1, feedback and commands none.

`create_agent()` builds the full system: Phase 1's retriever on the local index
plus the LLM extractor and recommender when `LLMDUCKT_API_KEY` is set in `.env`
(otherwise it logs a warning and runs offline with rule-based/template components;
`use_llm=False` forces offline mode). Tests always use a mock catalog and never call
the LLM.

**Preference elicitation (2.5):** vague requests (no product type or platform) get a
clarifying question with example options (max. 2 in a row, then it recommends anyway).
Broad requests get results immediately plus one tailored option per answer, each
offered once per session: genres for games, brands for accessories (taken from the
retrieved products), "gift? for whom?", or a budget (`proactive_option` in `nodes.py`).

**Local LLM (Ollama, no quota):** set in `.env`
`LLM_PROVIDER="ollama"`, `OLLAMA_MODEL="qwen3.5:9b-32k"` (any Ollama model with tool
support) and keep `OLLAMA_REASONING_EFFORT="none"` (Qwen otherwise thinks for minutes).
Ollama is reached through its OpenAI-compatible endpoint, so no extra dependency is
needed. Measured with qwen3.5 9B on a laptop: ~5 s per question, ~20-25 s per
recommendation turn; quality is lower than gpt-5-mini, which the code-side checks below
compensate for. Switch back with `LLM_PROVIDER="llmduckt"`.

**Preference extraction (2.4):** `LLMPreferenceExtractor` (`src/agents/llm_extractor.py`)
makes one structured-output LLM call per user message and returns a `PreferenceUpdate`
(only what the message says; withdrawn wishes go to `clear`). Platform names are mapped
to exact, verified catalog labels in code (`src/agents/platforms.py`, 27 platforms incl.
legacy consoles); unknown platforms become search keywords instead of filters. On any
LLM failure it falls back to the rule-based extractor. Code-side checks: the free
rule-based extractor fills key fields the LLM missed (product type, platform, prices,
rating; LLM values win), "cheaper" is a fixed rule (−30 %), removing preferences
(`clear`) requires explicit wording such as "no budget", and `"None"` strings from small
models are repaired. Try it (costs one prompt per message):

```bash
python -m src.agents.llm_extractor "a game for my kid" "switch, under 40"
```

**Recommendation (2.6):** `retrieve` fetches candidates with the user's hard filters
(platform, price, rating), removes disliked and already liked items, excluded terms,
duplicate listings of the same product (normalized titles) and
items whose catalog labels contradict the wanted product type (e.g. accessories when a
*game* was asked for; on Switch 80% of the products are accessories, and >83% of products
per platform carry a game/hardware label). Label-confirmed items rank first. `LLMRecommender` (`src/agents/llm_recommender.py`) then makes
one LLM call that picks up to 3 of the 8 candidates by number and explains each pick,
also considering products the user liked. All card fields (title, price, rating, ...)
are copied from the catalog in code, so the LLM cannot invent products or numbers; on
any LLM failure the template recommender is used (it ignores likes). Measured live: a
recommendation turn takes about 4-7 s (occasional LLM outliers up to ~17 s), a clarifying
question about 2 s, with `LLM_REASONING_EFFORT="low"` (default; without it gpt-5-mini
needs ~8 s per call). A recommendation turn uses 2 prompts (extraction +
recommendation), a clarifying question 1.

```text
START ─┬─ feedback ─► apply_feedback ─► END
       └─ message ──► input_guardrail ─┬─ blocked ─► refuse ─► END
                                       └─ ok ─► extract_preferences ─┬─ vague ────► clarify ─────────────┐
                                                                     └─ specific ─► retrieve ─► recommend ┤
                                                                                         output_guardrail ◄┘ ─► END
```

## For Phase 3 (guardrails)

Implement `Guardrail.check(state) -> GuardrailResult(passed, reason, sanitized_text)`
from `src/guardrails/base.py` and pass instances to the graph; the exact semantics are
documented in that file.

```python
agent = create_agent(input_guardrails=[OffTopicGuardrail(), ...],
                     output_guardrails=[CatalogVerificationGuardrail(retriever), ...])
```

Input guardrails see the latest user message in `state["messages"][-1]`; output guardrails
see `state["draft_response"]` and `state["recommendations"]` (each has an `item_id`).

# Phase 3 Handoff: Guardrails and Quality

Phase 3 adds input and output checks in `src/guardrails/`. Each guardrail uses the shared `Guardrail.check(state) -> GuardrailResult` interface and can be tested or replaced independently. The checks are enabled by default in `create_agent()`.

## Implemented

- **Input guardrails:** empty input, prompt injection, inappropriate language, and off-topic requests. Valid shopping queries and follow-up refinements are allowed.
- **Output guardrails:** catalog verification, explanation grounding, safety checks, and output format validation. Product IDs and details are checked against the catalog before recommendations are shown.

The checks are rule-based and do not require additional LLM calls. If an output check fails, the agent removes the unverified recommendations and returns a safe response.

## Testing

The tests cover valid and adversarial inputs, invalid product data, unsafe responses, and edge cases. They use mock data and do not need an LLM API key.

```bash
python -m pytest -q src/tests/test_guardrails_input.py src/tests/test_guardrails_output.py src/tests/test_guardrails_integration.py
python -m pytest -q src/tests
```

Latest reported full test run (November 30, 2026): **272 passed, 2 skipped, 0 failed**.

## For Phase 4 (UI)

```python
from langchain_core.messages import HumanMessage
from src.agents import create_agent

agent = create_agent()   # full system (real index + LLM); create once, reuse for all sessions
config = {"configurable": {"thread_id": session_id}}
state = agent.invoke({"messages": [HumanMessage(user_text)]}, config)          # chat / refine
state = agent.invoke({"feedback": {"action": "like", "item_id": iid}}, config)  # or "dislike"

state["messages"][-1].content   # agent reply (Markdown)
state["recommendations"]        # list[RecommendationItem] -> product cards
state["preferences"]            # current UserPreferences (optional "your filters" panel)
```

Tests (offline, never call the LLM): `python -m pytest -q src/tests/test_agent_schemas.py src/tests/test_agent_graph.py src/tests/test_llm_extractor.py src/tests/test_llm_recommender.py src/tests/test_cli.py`
