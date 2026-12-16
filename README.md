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

**Results on LongMemEval-S (150 held-out test questions, one run).** The graph arm finds all of a
question's gold evidence more often than both baselines at every budget. At 1024 tokens all-gold
recall is 76.6% against 64.5% for hybrid and 44.7% for dense: **+12.1 pp over hybrid [95% CI +5.7,
+18.4]** and **+31.9 pp over dense [+23.4, +40.4]** (141 scored questions). The gain is largest on
temporal-reasoning questions (+23.4 pp over hybrid). **It does not carry over to answers:** on the
68 knowledge-update and temporal-reasoning test questions, QA accuracy at 2048 tokens is 70.6% for
graph against 72.1% for hybrid (−1.5 pp [−7.4, +4.4]) and 61.8% for dense (+8.8 pp [−2.9, +20.6]).
The 3 abstention variants among those types were answered correctly by every arm.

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

### Headline 1: evidence recall at a fixed budget (test)
All-gold-evidence recall, 141 scored questions (['test:150']); 95% bootstrap intervals.

| Arm | 512 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| dense | 29.1% [22.0%, 36.9%] | 44.7% [36.9%, 52.5%] | 62.4% [54.6%, 70.2%] |
| hybrid | 51.1% [42.6%, 58.9%] | 64.5% [56.7%, 72.3%] | 77.3% [70.2%, 84.4%] |
| graph | 58.9% [51.1%, 67.4%] | 76.6% [69.5%, 83.7%] | 83.7% [77.3%, 89.4%] |
| graph:no-facts-block | 62.4% [54.6%, 70.2%] | 75.2% [68.1%, 82.3%] | 83.7% [77.3%, 89.4%] |
| graph:no-expansion | 53.9% [45.4%, 62.4%] | 70.9% [63.1%, 78.0%] | 77.3% [70.2%, 84.4%] |

| Paired difference | 512 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| graph - dense | +29.8 pp [+22.0, +37.6] (43 won, 1 lost) | +31.9 pp [+23.4, +40.4] (48 won, 3 lost) | +21.3 pp [+14.2, +28.4] (31 won, 1 lost) |
| graph:no-facts-block - dense | +33.3 pp [+25.5, +41.2] (48 won, 1 lost) | +30.5 pp [+22.0, +39.0] (46 won, 3 lost) | +21.3 pp [+14.2, +28.4] (31 won, 1 lost) |
| graph:no-expansion - dense | +24.8 pp [+17.7, +32.6] (36 won, 1 lost) | +26.2 pp [+18.4, +34.0] (40 won, 3 lost) | +14.9 pp [+8.5, +21.3] (23 won, 2 lost) |
| graph - hybrid | +7.8 pp [+0.7, +14.9] (19 won, 8 lost) | +12.1 pp [+5.7, +18.4] (20 won, 3 lost) | +6.4 pp [+2.8, +10.6] (9 won, 0 lost) |
| graph:no-facts-block - hybrid | +11.3 pp [+4.3, +18.4] (23 won, 7 lost) | +10.6 pp [+4.3, +17.0] (19 won, 4 lost) | +6.4 pp [+2.8, +10.6] (9 won, 0 lost) |
| graph:no-expansion - hybrid | +2.8 pp [-3.5, +9.2] (12 won, 8 lost) | +6.4 pp [+2.1, +11.3] (10 won, 1 lost) | +0.0 pp [-2.1, +2.1] (1 won, 1 lost) |

Per category at 1024 tokens (all-gold recall; graph minus hybrid, paired).

| Category | n | dense | hybrid | graph | graph - hybrid |
|---|---|---|---|---|---|
| abstention | 2 | 50.0% | 100.0% | 100.0% | +0.0 pp [+0.0, +0.0] |
| knowledge-update | 21 | 38.1% | 76.2% | 81.0% | +4.8 pp [-9.5, +19.0] |
| multi-session | 33 | 24.2% | 54.5% | 66.7% | +12.1 pp [-3.0, +27.3] |
| single-session-assistant | 18 | 100.0% | 94.4% | 94.4% | +0.0 pp [+0.0, +0.0] |
| single-session-preference | 5 | 60.0% | 60.0% | 60.0% | +0.0 pp [+0.0, +0.0] |
| single-session-user | 15 | 73.3% | 86.7% | 93.3% | +6.7 pp [+0.0, +20.0] |
| temporal-reasoning | 47 | 29.8% | 46.8% | 70.2% | +23.4 pp [+12.8, +36.2] |

### Headline 2: QA accuracy on knowledge-update and temporal-reasoning questions (test)
QA accuracy at 2048 tokens; answers by `gemini:gemini-3.1-flash-lite`, judged by `gemini:gemini-3.5-flash-lite`; 71 questions, 0 undecided verdicts (counted wrong).

| Questions | n | dense | hybrid | graph | graph - dense | graph - hybrid |
|---|---|---|---|---|---|---|
| knowledge-update + temporal-reasoning | 68 | 61.8% [50.0%, 73.5%] | 72.1% [60.3%, 82.4%] | 70.6% [58.8%, 80.9%] | +8.8 pp [-2.9, +20.6] | -1.5 pp [-7.4, +4.4] |
| knowledge-update | 21 | 85.7% [71.4%, 100.0%] | 95.2% [85.7%, 100.0%] | 90.5% [76.2%, 100.0%] | +4.8 pp [-9.5, +19.0] | -4.8 pp [-14.3, +0.0] |
| temporal-reasoning | 47 | 51.1% [36.2%, 66.0%] | 61.7% [46.8%, 74.5%] | 61.7% [46.8%, 74.5%] | +10.6 pp [-4.3, +25.5] | +0.0 pp [-8.5, +8.5] |
| abstention | 3 | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |

Judge check: `gemini:gemini-3.5-flash-lite` on 50 cases with labels known by construction: agreement 100.0%, Cohen's kappa 1.00, true-positive rate 100.0%, true-negative rate 100.0%, 0 undecided.

The headline numbers are the `graph - dense` and `graph - hybrid` rows: graph uses the caps tuned on
dev, with the 15% facts block. The two ablations reuse those caps. `graph:no-facts-block` gives the
whole budget to turns. `graph:no-expansion` keeps only the hybrid seeds' own facts and their
supersession links, with no one-hop expansion. Two things stand out:

- The one-hop expansion gives at least half of the gain over hybrid at every budget. Without it,
  the margin is +2.8, +6.4 and +0.0 pp instead of +7.8, +12.1 and +6.4 pp (512, 1024 and 2048
  tokens).
- The facts block costs recall at 512 tokens: without it the arm scores 62.4% against 58.9%. At 2048
  tokens it costs nothing. It was non-empty for 93 of the 150 test questions; over all 150 it averaged 1.2,
  2.5 and 3.5 fact lines at the three budgets.

The tuned caps use no direct fact search (`fact_k = 0`), and they do not skip hub entities
(`max_degree = 1000`). Almost every fact has `user` as its subject, so the expansion through `user`
in practice adds the four user facts closest to the question. That works like a small fact search
seeded from the hybrid hits, more than a walk along specific relations. Each fact's other entity adds
up to four more facts.

**Dev (30 questions, 29 scored; the caps were tuned on these, so these numbers are optimistic):**
graph minus hybrid was +27.6 pp [+13.8, +44.8] at 512 tokens, +10.3 pp [+0.0, +20.7] at 1024 and
+3.4 pp [+0.0, +10.3] at 2048. The test set shows the gain at 1024 tokens holding up, while the large
dev gain at 512 tokens shrinks to +7.8 pp.

**Retrieval gains did not become QA gains.** At 2048 tokens graph answered 70.6% of the 68
knowledge-update and temporal-reasoning questions correctly, and hybrid 72.1%. Over all categories,
graph's recall lead at that budget is 6.4 pp; it does not show up in the answers. Joining the two
result files: graph had every gold turn in context for 56 of the 68 questions and hybrid for 50. Yet
graph answered 10 of its 56 wrong, and hybrid answered 7 right without complete evidence. With a
flash-lite answer model, having the evidence was not the limiting step on these questions.

**Baseline check.** The dense baseline is implemented directly on sqlite-vec. Given the same
vectors, a stock LlamaIndex `VectorStoreIndex` retriever returned the same top-20 chunk set on all
180 dev and test questions, in the same order on 176. Packed at each budget, it gave the same
all-gold recall on all 170 scored questions (`results/llamaindex_crosscheck.json`).

**Cost.** Fact extraction for the 180 histories took 180 requests to `gemini-3.5-flash-lite`:
2,778,431 prompt tokens and 440,708 completion tokens, on the free tier. Retrieval scoring uses no
LLM and runs on CPU.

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
(capped per entity, ranked by similarity to the question, optionally skipping hub entities); every
superseded fact pulls its newest successor in ahead of it. The facts' source turns are fused with the hybrid ranking, and a facts
block with validity intervals takes a fixed 15% of the budget. Caps were tuned on dev questions only.

## Limits

- **Better retrieval did not mean better answers here.** The headline recall gains did not show up
  in QA accuracy against hybrid. Recall at a budget measures what the agent could see, not what it
  gets right.
- **Small slices, one run.** 150 test and 30 dev questions out of 500, picked by a seeded hash, with
  each configuration run once. Intervals come from bootstrapping over questions. They do not cover
  run-to-run variation in the LLM extraction, and per-category slices are small.
- **Free-tier models.** Extraction, answering and judging use Gemini flash-lite models on the free
  tier, with minimal reasoning. A stronger extractor would probably give the graph arm more to work
  with; this was not tested.
- **The extractor sees user turns only.** This keeps the cost down. Facts that only the assistant
  stated (for example a recommendation the user asks about later) reach the graph arm only through
  its hybrid seeds.
- **Entity resolution is string normalisation.** It has no embedding or LLM merge step, so "my
  Honda" and "the car" stay two entities.
- **The judge's agreement is an upper bound.** The calibration cases have labels known by
  construction, which makes them easier than real answers. No person graded the real answers.
- **Day-granular memory cut-off.** Turns from later on the question's own calendar day count as
  known; see [method](docs/method.md#data) for why.
- **LlamaIndex is used only as a cross-check of the dense baseline** (see above). It is not part of
  the system.
- **Not built (by design):** a graph database server, fact consolidation or forgetting, multi-user
  auth, custom embedding training, multi-agent orchestration.
- **Tuned on 29 scored dev questions.** The grid has 162 settings, so the dev numbers are optimistic.
  The test numbers are the ones to quote.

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
