---
title: recallgraph
emoji: 🧠
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Temporal graph memory for chat agents vs vector RAG
---

# recallgraph

**Bitemporal knowledge-graph memory for chat agents, measured head to head against vector RAG.**

A chat agent's memory has to handle facts that change. "I live in Bengaluru" in January and "we moved
to Pune" in December are both in the history; a vector search over turns returns whichever sounds
closer to the question. recallgraph stores dated facts with **when they were true** and **when the
agent learned them**, links a newer value to the one it replaces with a `supersedes` edge, and
retrieves with BM25 + dense vectors + a capped one-hop graph expansion and a **latest-valid-fact**
rule. It is compared with dense RAG and hybrid BM25 + dense RAG **at the same context-token
budget** on LongMemEval, and ships with a small web demo that shows, for each answer, the cited turns
and the retrieved subgraph.

RESULTS_SUMMARY

```mermaid
flowchart LR
    H([Timestamped sessions]) --> I[ingest<br/>turns -> chunks]
    I --> E[extract<br/>LLM: dated triples<br/>+ entity resolution]
    I --> V[(sqlite-vec<br/>chunk vectors)]
    I --> B[(FTS5<br/>BM25)]
    E --> G[(SQLite graph<br/>facts + supersedes edges<br/>valid time + learned time)]
    Q([Question + date]) --> R{retrieve<br/>same token budget}
    V --> R
    B --> R
    G --> R
    R -->|dense / hybrid / graph| A[LangGraph agent<br/>answer with citations or abstain<br/>SqliteSaver checkpoints]
    A --> W([Web UI: answer, cited turns, subgraph])
    R --> S[[eval: recall at budget, no LLM<br/>QA accuracy, judged]]
```

## Try it in a minute (no API key)

```bash
pip install -e .
(cd web && npm ci && npm run build)
recallgraph serve          # http://127.0.0.1:8000
```

The demo loads a made-up user's 16 months of chats (nine sessions; they move city, change jobs, set
new running records, adopt a dog). With no `GEMINI_API_KEY` set it runs in **replay mode**: retrieval
runs for real on the stored vectors, and the answers come from recorded model responses, so the
preset questions work offline and give the same answer every time. Pick an arm (dense, hybrid,
graph) or "Compare all arms". Set `GEMINI_API_KEY` to ask your own questions (live mode).

Or with Docker (the same image is ready for a Hugging Face Space with the Docker SDK; the header at
the top of this file is the Space config):

```bash
docker build -t recallgraph . && docker run -p 7860:7860 recallgraph
```

## Results

RESULTS_TABLES

Method details, including every model id, are in [docs/method.md](docs/method.md); raw per-question
results are in [results/](results/). Reproduce with `scripts/run_eval.sh`.

## How it works

| Module | What it does |
|---|---|
| `ingest` | Sessions sorted by date and relabelled `S01`, `S02`, ...; turns split into chunks of at most 200 tokens (tiktoken `cl100k_base`). |
| `extract` | An LLM reads the user turns and returns `(subject, relation, object, valid_from, valid_to, exclusive)` with the source turn. Entity names and relation names are normalised. Each session's extraction and every raw LLM response is cached on disk by content hash, so reruns cost nothing. |
| `store` | One SQLite file per user: chunks, FTS5 BM25, sqlite-vec vectors, entities, facts and `supersedes` edges. Bitemporal queries: `facts_as_of(valid_at, known_at)`, `valid_to(fact, known_at)`, `latest(fact, known_at)`, `history(subject, relation)`. |
| `retrieve` | dense, hybrid (RRF of BM25 and dense) and graph arms, all packed greedily into the same token budget. |
| `agent` | A LangGraph `StateGraph`: retrieve -> answer with turn citations, or abstain; citations not in the context are flagged; state checkpointed with `SqliteSaver`. |
| `evaluate` | LongMemEval: all-gold-evidence recall at a budget (no LLM), QA accuracy with an LLM judge and its agreement on labelled cases, paired bootstrap intervals, per-category slices. |
| `server` + `web/` | FastAPI and a Vite + TypeScript page with an SVG force layout, no UI framework. Replay mode serves recorded responses. |

**Supersession.** A fact on an exclusive relation (one value at a time: where the user lives, a job
title, a personal best) is linked to the previous and next facts on the same subject and relation in
valid time. The edge carries the time the agent learned it, so the store can answer "where did the
agent think the user lived in March, as of what it knew in February": facts and edges recorded later
do not count. Accumulating relations (visited, bought, likes) never supersede.

```python
b = st.add_fact(Fact("user", "lives_in", "bengaluru", valid_from="2024-01-14", recorded_at="2024-01-14", source_turn="S01.1", exclusive=True))
p = st.add_fact(Fact("user", "lives_in", "pune", valid_from="2025-01-03", recorded_at="2025-01-10", source_turn="S07.1", exclusive=True))
st.facts_as_of("2025-03-01", known_at="2024-12-31")  # -> [b]: the move was not known yet
st.facts_as_of("2025-03-01", known_at="2025-03-01")  # -> [p]
st.valid_to(b)  # -> "2025-01-03T00:00"
```

**The graph arm.** Hybrid retrieval gives seed chunks. Facts come from those seed turns and from
BM25 + dense search over fact text; the top seed facts are expanded by one hop over shared entities
(capped per entity, skipping hub entities such as the user); every superseded fact pulls its newest
successor in ahead of it. The facts' source turns are fused with the hybrid ranking, and a facts
block with validity intervals takes a fixed 15% of the budget. Caps were tuned on dev questions only.

## Limits

RESULTS_LIMITS

## Related work

- **Zep / [Graphiti](https://github.com/getzep/graphiti)** (Rasmussen et al., 2025): a temporal
  knowledge graph for agent memory with bitemporal edges (valid and transaction time) and edge
  invalidation. recallgraph borrows the bitemporal idea at a much smaller scale: no graph database,
  no community summaries, string-based entity resolution.
- **[MemGPT / Letta](https://github.com/letta-ai/letta)** (Packer et al., 2023): the agent manages
  its own memory tiers with function calls. recallgraph's memory is built outside the agent's loop.
- **[GraphRAG](https://github.com/microsoft/graphrag)** (Edge et al., 2024): entity graphs and
  community summaries for global questions over a corpus. recallgraph targets per-user, time-varying
  facts instead.
- **[LongMemEval](https://github.com/xiaowu0162/longmemeval)** (Wu et al., ICLR 2025): the benchmark
  used here; its paper also finds fact-augmented keys and time-aware query expansion help retrieval.

## Development

```bash
pip install -e ".[dev]"
pytest -q && ruff check .
(cd web && npm ci && npm run build)
```

The tests need no API key: model calls are scripted or replayed, including the committed demo.

MIT licence.
