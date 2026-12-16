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

Live site: [wi-fi2.github.io/recallgraph](https://wi-fi2.github.io/recallgraph/)

**Bitemporal knowledge-graph memory for chat agents, measured head to head against vector RAG.**

A chat agent's memory has to handle facts that change. "I live in Bengaluru" in January and "we moved
to Pune" in December are both in the history; a vector search over turns returns whichever sounds
closer to the question. recallgraph stores dated facts with **when they were true** and **when the
agent learned them**, links a newer value to the one it replaces with a `supersedes` edge, and
retrieves with BM25 + dense vectors + a capped one-hop graph expansion and a **latest-valid-fact**
rule. It is compared with dense RAG and hybrid BM25 + dense RAG **at the same context-token
budget** on LongMemEval, and ships with a small web demo that shows, for each answer, the cited turns
and the retrieved subgraph.

**Results on LongMemEval-S (150 held-out test questions, 141 scored, one run).** At equal context
budgets of 512, 1024 and 2048 tokens, the graph arm found all of a question's gold evidence for
58.2%, 75.2% and 83.0% of questions. Hybrid found 46.8%, 63.8% and 78.0%, and dense 28.4%, 44.7% and
61.7%. That is **+11.3, +11.3 and +5.0 pp over hybrid** (95% CI at 1024: +5.7 to +17.7) and +29.8,
+30.5 and +21.3 pp over dense. **A no-LLM control does better still.** The extractor reads only user
turns, and 94% of test gold evidence turns are user turns. Hybrid retrieval with user turns' scores
doubled (factor picked on dev) scored 73.0%, 85.8% and 92.9%, so the graph arm trails it by 14.9,
10.6 and 9.9 pp (CI at 1024: −17.7 to −3.5). On this benchmark, the graph arm's gain over hybrid is
better explained by its focus on user turns than by graph structure: treat it as an LLM-built fact
index over user turns, which cost about 3.2M extraction tokens the baselines did not spend. **No QA
gain was detected:** on the 68 answerable knowledge-update and temporal-reasoning test questions at 2048 tokens, graph answered 73.5% correctly and hybrid 72.1%: +1.5 pp [−5.9, +8.8], with graph right and hybrid wrong on 4 questions and the reverse on 3. Dense answered 61.8% (graph minus dense +11.8 pp [+1.5, +22.1]). QA for the control arm was not run: the judge's free-tier quota ran out.

Several bugs (budget accounting, temporal edge cases) were fixed **after** the first test run, with
no re-tuning; the control arm was also added then. Both sets of numbers are below and in
[docs/method.md](docs/method.md#changes-made-after-the-first-test-run).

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
recallgraph warmup         # once, with network: caches the tokenizer (tiktoken cl100k_base)
(cd web && npm ci && npm run build)
recallgraph serve          # http://127.0.0.1:8000
```

The demo loads a made-up user's 16 months of chats (nine sessions; they move city, change jobs, set
new running records, adopt a dog). With no `GEMINI_API_KEY` set it runs in **replay mode**: retrieval
runs for real on the stored vectors, and the answers come from recorded model responses. After
`recallgraph warmup` it needs no network at all, and every preset gives the same answer every time.
Pick an arm (dense, hybrid, graph) or "Compare all arms". The two presets marked with a budget (160
tokens) were picked to show the arms disagreeing on a changed fact. They are an illustration, not
evidence. Set `GEMINI_API_KEY` to ask your own questions (live mode; `recallgraph warmup --live` also
caches the embedding model).

Or with Docker (the same image is ready for a Hugging Face Space with the Docker SDK; the header at
the top of this file is the Space config; the image runs the warm-up at build time):

```bash
docker build -t recallgraph . && docker run -p 7860:7860 recallgraph
```

## Results

### Headline 1: evidence recall at a fixed budget (test)
All-gold-evidence recall, 141 scored questions (['test:150']); 95% bootstrap intervals.

| Arm | 512 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| dense | 28.4% [21.3%, 36.2%] | 44.7% [36.9%, 52.5%] | 61.7% [53.9%, 69.5%] |
| hybrid | 46.8% [38.3%, 55.3%] | 63.8% [56.0%, 71.6%] | 78.0% [70.9%, 85.1%] |
| hybrid+userboost | 73.0% [65.2%, 80.1%] | 85.8% [79.4%, 91.5%] | 92.9% [88.7%, 97.2%] |
| graph | 58.2% [50.4%, 66.7%] | 75.2% [68.1%, 82.3%] | 83.0% [76.6%, 88.7%] |
| graph:no-facts-block | 60.3% [52.5%, 68.8%] | 74.5% [67.4%, 81.6%] | 83.7% [77.3%, 89.4%] |
| graph:no-expansion | 54.6% [46.1%, 63.1%] | 68.1% [60.3%, 75.9%] | 78.0% [70.9%, 85.1%] |

| Paired difference | 512 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| graph - dense | +29.8 pp [+22.0, +37.6] (43 won, 1 lost) | +30.5 pp [+22.0, +39.0] (46 won, 3 lost) | +21.3 pp [+14.2, +28.4] (31 won, 1 lost) |
| graph:no-facts-block - dense | +31.9 pp [+24.1, +39.7] (46 won, 1 lost) | +29.8 pp [+22.0, +38.3] (45 won, 3 lost) | +22.0 pp [+14.9, +29.1] (32 won, 1 lost) |
| graph:no-expansion - dense | +26.2 pp [+19.1, +34.0] (38 won, 1 lost) | +23.4 pp [+16.3, +30.5] (35 won, 2 lost) | +16.3 pp [+9.9, +23.4] (25 won, 2 lost) |
| graph - hybrid | +11.3 pp [+4.3, +18.4] (23 won, 7 lost) | +11.3 pp [+5.7, +17.7] (18 won, 2 lost) | +5.0 pp [+2.1, +8.5] (7 won, 0 lost) |
| graph:no-facts-block - hybrid | +13.5 pp [+5.7, +21.3] (26 won, 7 lost) | +10.6 pp [+5.0, +17.0] (18 won, 3 lost) | +5.7 pp [+2.1, +9.9] (8 won, 0 lost) |
| graph:no-expansion - hybrid | +7.8 pp [+2.1, +14.2] (15 won, 4 lost) | +4.3 pp [+0.7, +8.5] (7 won, 1 lost) | +0.0 pp [-2.1, +2.1] (1 won, 1 lost) |
| graph - hybrid+userboost | -14.9 pp [-23.4, -6.4] (10 won, 31 lost) | -10.6 pp [-17.7, -3.5] (6 won, 21 lost) | -9.9 pp [-15.6, -5.0] (1 won, 15 lost) |
| graph:no-facts-block - hybrid+userboost | -12.8 pp [-21.3, -4.3] (12 won, 30 lost) | -11.3 pp [-18.4, -4.3] (6 won, 22 lost) | -9.2 pp [-14.9, -4.3] (1 won, 14 lost) |
| graph:no-expansion - hybrid+userboost | -18.4 pp [-27.0, -9.9] (9 won, 35 lost) | -17.7 pp [-25.5, -9.9] (5 won, 30 lost) | -14.9 pp [-21.3, -9.2] (0 won, 21 lost) |

The budget counts the whole rendered context: headings, separators, the facts block and the turns.
`hybrid+userboost` is the control: hybrid with the fused score of user-turn chunks multiplied by 2.0.
The factor was picked on dev from 8 values, on the same objective used to tune the graph caps; on dev
it scored 0.920 against 0.897 for the tuned graph arm and 0.759 for hybrid. The graph arm uses the
caps tuned on dev, with a 15% facts block. `graph:no-facts-block` gives the whole budget to turns, and
`graph:no-expansion` drops the one-hop expansion.

**What the control shows.** The graph arm beats plain hybrid, but it loses to a one-line change that
needs no LLM: rank user turns higher. The control does worst where the evidence is something the
assistant said (single-session-assistant: 72.2% against 94.4% for hybrid and graph at 1024 tokens);
elsewhere it leads or ties. The graph arm's claim that survives is narrow: an LLM fact index over user
turns adds recall over hybrid. The claim that graph structure or supersession is what helps does not
survive this control.

Per category at 1024 tokens (all-gold recall; graph minus a baseline, paired).

| Category | n | dense | hybrid | hybrid+userboost | graph | graph - hybrid | graph - hybrid+userboost |
|---|---|---|---|---|---|---|---|
| abstention | 2 | 50.0% | 100.0% | 100.0% | 100.0% | +0.0 pp [+0.0, +0.0] | +0.0 pp [+0.0, +0.0] |
| knowledge-update | 21 | 42.9% | 76.2% | 100.0% | 81.0% | +4.8 pp [-9.5, +19.0] | -19.0 pp [-38.1, -4.8] |
| multi-session | 33 | 24.2% | 54.5% | 87.9% | 66.7% | +12.1 pp [+0.0, +27.3] | -21.2 pp [-36.4, -9.1] |
| single-session-assistant | 18 | 100.0% | 94.4% | 72.2% | 94.4% | +0.0 pp [+0.0, +0.0] | +22.2 pp [+0.0, +44.4] |
| single-session-preference | 5 | 60.0% | 60.0% | 80.0% | 60.0% | +0.0 pp [+0.0, +0.0] | -20.0 pp [-60.0, +0.0] |
| single-session-user | 15 | 73.3% | 86.7% | 100.0% | 93.3% | +6.7 pp [+0.0, +20.0] | -6.7 pp [-20.0, +0.0] |
| temporal-reasoning | 47 | 27.7% | 44.7% | 78.7% | 66.0% | +21.3 pp [+10.6, +34.0] | -12.8 pp [-23.4, -2.1] |

The category rows and the ablations are **exploratory**: small groups and many comparisons, with no
correction for multiple comparisons. In particular, the core supersession idea showed **no
measurable effect**: on the 21 knowledge-update questions graph minus hybrid is +4.8 pp [−9.5,
+19.0].

**Ablations.** Removing the expansion (graph minus hybrid): 512 tokens: +11.3 -> +7.8 pp, net wins 16 -> 11 (5 of 16 lost, 31%); 1024 tokens: +11.3 -> +4.3 pp, net wins 16 -> 6 (10 of 16 lost, 62%); 2048 tokens: +5.0 -> +0.0 pp, net wins 7 -> 0 (7 of 7 lost, 100%). The first version of this README said the expansion gave "at least half"
of the gain at every budget; with the first-run numbers it was 8 of 17 net wins (47%) at 1024 tokens.
With the tuned caps the expansion is mostly a similarity search over the user's facts: `fact_k = 0`
turns off direct fact search and `max_degree = 1000` turns off hub skipping, and almost every fact has
`user` as its subject, so expanding through `user` adds the four user facts closest to the question.
The facts block made little difference: with and without it, graph scored 58.2% / 60.3% at 512, 75.2% / 74.5% at 1024, 83.0% / 83.7% at 2048 tokens. Facts block (graph, all 150 questions): non-empty for 93 at 512, 93 at 1024, 93 at 2048 tokens; mean fact lines 1.2, 2.4, 3.5.

**Dev (30 questions, 29 scored; the graph caps and the boost were tuned on these, so these numbers
are optimistic):** graph minus hybrid was +24.1 pp [+10.3, +41.4] at 512 tokens, +13.8 pp [+3.4,
+27.6] at 1024 and +3.4 pp [+0.0, +10.3] at 2048 (first run: +27.6, +10.3 and +3.4). Graph minus
hybrid+userboost was +0.0, +0.0 and −6.9 pp.

**Robustness to split leakage.** The split is by question id, and 3 test questions belong to a
question family (an answerable question and its `_abs` twin) with a member in dev or in the judge
check. Without them: on 139 scored questions, graph minus hybrid is +11.5 pp [+4.3, +18.7], +11.5 pp [+5.8, +17.3], +5.0 pp [+1.4, +9.4] and graph minus hybrid+userboost -15.1 pp [-23.7, -6.5], -10.8 pp [-18.0, -3.6], -9.4 pp [-14.4, -4.3] at 512, 1024 and 2048 tokens; on QA (67 questions) graph minus hybrid is +1.5 pp [-6.0, +9.0]. The conclusions do not change.

### Headline 2: QA accuracy on knowledge-update and temporal-reasoning questions (test)
QA accuracy at 2048 tokens; answers by `gemini:gemini-3.1-flash-lite`, judged by `gemini:gemini-3.5-flash-lite`; 71 questions, 0 undecided verdicts (counted wrong).

| Questions | n | dense | hybrid | graph | graph - dense | graph - hybrid |
|---|---|---|---|---|---|---|
| knowledge-update + temporal-reasoning | 68 | 61.8% [50.0%, 73.5%] | 72.1% [60.3%, 82.4%] | 73.5% [63.2%, 83.8%] | +11.8 pp [+1.5, +22.1] (11 won, 3 lost) | +1.5 pp [-5.9, +8.8] (4 won, 3 lost) |
| knowledge-update | 21 | 90.5% [76.2%, 100.0%] | 95.2% [85.7%, 100.0%] | 90.5% [76.2%, 100.0%] | +0.0 pp [-14.3, +14.3] (1 won, 1 lost) | -4.8 pp [-14.3, +0.0] (0 won, 1 lost) |
| temporal-reasoning | 47 | 48.9% [34.0%, 63.8%] | 61.7% [46.8%, 74.5%] | 66.0% [53.2%, 78.7%] | +17.0 pp [+4.3, +31.9] (10 won, 2 lost) | +4.3 pp [-6.4, +14.9] (4 won, 2 lost) |
| abstention | 3 | 100.0% [100.0%, 100.0%] | 66.7% [0.0%, 100.0%] | 100.0% [100.0%, 100.0%] | +0.0 pp [+0.0, +0.0] (0 won, 0 lost) | +33.3 pp [+0.0, +100.0] (1 won, 0 lost) |

**No difference between graph and hybrid was detected.** The paired comparison rests on 7 discordant questions (graph right and hybrid wrong on 4, the reverse on 3), far too few to tell the arms apart. Against dense, graph answered 11 questions right that dense got wrong, and 3 the other way (+11.8 pp [+1.5, +22.1]); it is one slice and one run, so treat it as suggestive. QA joined with recall at 2048 tokens: dense: all gold in context for 38 of 68, of which 5 judged wrong; 9 judged right without it; hybrid: all gold in context for 51 of 68, of which 7 judged wrong; 5 judged right without it; graph: all gold in context for 55 of 68, of which 8 judged wrong; 3 judged right without it. With a flash-lite answer model, having the evidence was not the limiting step on these questions.

**The control arm's QA was not run.** The judge model's free-tier daily quota ran out after 6 of the 71 questions, so no QA number is reported for `hybrid+userboost`; its answers so far are cached, and a rerun of `scripts/run_eval.sh` resumes.

**The judge is unverified on real answers.** It agreed with all 50 constructed sanity-check cases
(gold restated, another question's answer, "I don't know" on abstention questions), but those are
far easier than real answers and are not a measure of its accuracy.
[`results/judge_audit_sheet.csv`](results/judge_audit_sheet.csv) holds 30 real answers (every
question where the judge split graph and hybrid, plus a seeded random sample) with an empty
`human_label` column for grading by hand. It has not been graded yet.

### Changes after the first test run

The first test run (one run, code at `e6de72a`) under-counted the context: headings and separators
were not counted, so the model saw up to 19 tokens over the budget (at 1024 tokens: 113/150 graph,
92/150 hybrid and 84/150 dense questions over, by at most 15 tokens). Fixing it moved the test
numbers as follows (graph minus hybrid, pp):

| | 512 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|
| first run | +7.8 [+0.7, +14.9] | +12.1 [+5.7, +18.4] | +6.4 [+2.8, +10.6] |
| corrected | +11.3 [+4.3, +18.4] | +11.3 [+5.7, +17.7] | +5.0 [+2.1, +8.5] |

Recall went from 58.9 / 76.6 / 83.7% to 58.2 / 75.2 / 83.0% for graph, 51.1 / 64.5 / 77.3% to
46.8 / 63.8 / 78.0% for hybrid and 29.1 / 44.7 / 62.4% to 28.4 / 44.7 / 61.7% for dense. Three more
fixes (closing every restated value on a change, not promoting a successor that is not valid yet,
filtering by date before truncating, ranking every chunk of a fact's source turn) changed no test
or dev score: the data does not exercise them. Each step is in
[`results/fix_steps.json`](results/fix_steps.json). QA was rerun with the corrected packer. On the 68 answerable questions graph went from 70.6% to 73.5%, while hybrid (72.1%) and dense (61.8%) scored the same as before; graph minus hybrid went from −1.5 pp [−7.4, +4.4] (2 won, 3 lost) to +1.5 pp [−5.9, +8.8] (4 won, 3 lost), and graph minus dense from +8.8 pp [−2.9, +20.6] to +11.8 pp [+1.5, +22.1]. Both runs read as no difference between graph and hybrid. The first-run file is [`results/qa_test_first_run.json`](results/qa_test_first_run.json).

**Baseline check.** The dense baseline is implemented directly on sqlite-vec. Given the same
vectors, a stock LlamaIndex `VectorStoreIndex` retriever returned the same top-20 chunk set on all
180 dev and test questions, in the same order on 176. Packed at each budget, it gave the same
all-gold recall on all 170 scored questions (`results/llamaindex_crosscheck.json`). Its first run
scored test gold before the tuning result was committed; see the
[method](docs/method.md#as-run-2026-12-16).

**Cost.** Fact extraction for the 180 histories took 180 requests to `gemini-3.5-flash-lite`:
2,778,431 prompt tokens and 440,708 completion tokens (3,219,139 in all), on the free tier. The
baselines and the control use no LLM before answering. Retrieval scoring uses no LLM and runs on CPU.

Every number above is in a committed file: [results/](results/) holds the raw per-question results,
[`results/audit.json`](results/audit.json) the data, split and run facts (`recallgraph audit`), and
`recallgraph report` prints the tables. Method details, including every model id, are in
[docs/method.md](docs/method.md). Reproduce with `scripts/run_eval.sh`.

## How it works

| Module | What it does |
|---|---|
| `ingest` | Sessions sorted by date and relabelled `S01`, `S02`, ...; turns split into chunks of at most 200 tokens (tiktoken `cl100k_base`). |
| `extract` | An LLM reads the user turns and returns `(subject, relation, object, valid_from, valid_to, exclusive)` with the source turn. Entity names and relation names are normalised. Each session's extraction and every raw LLM response is cached on disk by content hash, so reruns cost nothing. |
| `store` | One SQLite file per user: chunks, FTS5 BM25, sqlite-vec vectors, entities, facts and `supersedes` edges. Bitemporal queries: `facts_as_of(valid_at, known_at)`, `valid_to(fact, known_at)`, `latest(fact, known_at, valid_at)`, `history(subject, relation)`. |
| `retrieve` | dense, hybrid (RRF of BM25 and dense), the hybrid+userboost control and the graph arm, all packed greedily into the same budget, counted over the whole rendered context. |
| `agent` | A LangGraph `StateGraph`: retrieve -> answer with turn citations, or abstain; citations not in the context are flagged; state checkpointed with `SqliteSaver`. |
| `evaluate`, `audit` | LongMemEval: all-gold-evidence recall at a budget (no LLM), QA accuracy with an LLM judge, paired bootstrap intervals, per-category slices; split, usage and leakage checks. |
| `server` + `web/` | FastAPI and a Vite + TypeScript page with an SVG force layout, no UI framework. Replay mode serves recorded responses; one lock guards the shared SQLite connections. |

**Supersession.** A fact on an exclusive relation (one value at a time: where the user lives, a job
title, a personal best) is superseded by the first later fact in valid time with a different value;
restating a value does not supersede, and after A, A, B both A facts end when B starts. The edge
carries the time the agent learned it, so the store can answer "where did the agent think the user
lived in March, as of what it knew in February": facts and edges recorded later do not count. The
latest-valid-fact rule does not promote a successor whose validity has not started (a planned move).
Accumulating relations (visited, bought, likes) never supersede.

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
superseded fact pulls its newest successor in ahead of it. Every chunk of each fact's source turn is
fused with the hybrid ranking, and a facts block with validity intervals takes a fixed 15% of the
budget. Every candidate list is cut to what was known on the question's day before it is truncated.
Caps were tuned on dev questions only.

## Limits

- **A trivial control beats the graph arm on recall.** Boosting user turns in hybrid retrieval, with
  no LLM, scores 9.9 to 14.9 pp higher at every budget. The benchmark's evidence is mostly in user
  turns, which is exactly what both the extractor and the boost favour.
- **Better retrieval did not mean better answers here.** No QA difference between graph and hybrid
  was detected. Recall at a budget measures what the agent could see, not what it gets right.
- **Small slices, one run, fixes after the first test run.** 150 test and 30 dev questions out of
  500, picked by a seeded hash, with each configuration run once. Intervals come from bootstrapping
  over questions. They do not cover run-to-run variation in the LLM extraction, and per-category
  slices are small. Bugs were fixed after the test set had been scored (no re-tuning; see above).
- **Thin tuning.** 162 settings on 29 scored dev questions; the chosen caps beat the next ones by
  one dev question at one budget (0.897 against 0.885). The dev numbers are optimistic. The test
  numbers are the ones to quote.
- **The extraction prompt contains dev data.** Some of its examples are dev gold answers or come
  from dev evidence turns ([method](docs/method.md#memory)).
- **Free-tier models.** Extraction, answering and judging use Gemini flash-lite models on the free
  tier, with minimal reasoning. A stronger extractor would probably give the graph arm more to work
  with; this was not tested.
- **The extractor sees user turns only.** This keeps the cost down. Facts that only the assistant
  stated (for example a recommendation the user asks about later) reach the graph arm only through
  its hybrid seeds.
- **Entity resolution is string normalisation.** It has no embedding or LLM merge step, so "my
  Honda" and "the car" stay two entities.
- **The judge is unverified on real answers** (see above).
- **Day-granular memory cut-off.** Turns from later on the question's own calendar day count as
  known; see [method](docs/method.md#data) for why.
- **LlamaIndex is used only as a cross-check of the dense baseline** (see above). It is not part of
  the system.
- **Not built (by design):** a graph database server, fact consolidation or forgetting, multi-user
  auth, custom embedding training, multi-agent orchestration.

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

## Data licence and citation

The files in `results/` quote LongMemEval questions, gold answers and question ids. LongMemEval is
MIT-licensed, Copyright (c) 2024 Di Wu; the full notice is in [NOTICE](NOTICE). The dataset itself
is not in this repository: `scripts/run_eval.sh` downloads it. If you use these results, cite
LongMemEval:

```bibtex
@article{wu2024longmemeval,
  title={LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
  author={Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
  year={2024},
  eprint={2410.10813},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2410.10813}
}
```

## Development

```bash
pip install -e ".[dev]"
recallgraph warmup
pytest -q && ruff check . && ruff format --check .
(cd web && npm ci && npm run build)
```

The tests need no API key: model calls are scripted or replayed, including the committed demo.

MIT licence (code). See [NOTICE](NOTICE) for the LongMemEval data quoted in `results/`.
