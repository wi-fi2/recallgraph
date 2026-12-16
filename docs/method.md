# Method

This page says exactly what was measured and how, so the numbers in the README can be checked and
reproduced (`scripts/run_eval.sh`). Facts about the data, the split and the runs are computed by
`recallgraph audit` into [`results/audit.json`](../results/audit.json); the effect of each
post-test fix is in [`results/fix_steps.json`](../results/fix_steps.json).

## Changes made after the first test run

The test slice was first scored on 2026-12-16, with the code at commit `e6de72a`. A review then found bugs, and
they were fixed **after** that run. Nothing was re-tuned: the graph caps in
`results/tuning_dev.json` are the ones chosen before the first test run. The one new setting, the
`hybrid+userboost` factor, was picked on dev only. Both the first-run and the corrected numbers are
reported. The first-run files are in git history (committed in `4b63a06`), and
`results/fix_steps.json` has the retrieval summary after each fix.

| Fix (commit) | What was wrong | Effect on test retrieval |
|---|---|---|
| Budget counts the whole rendered context (`02c856b`) | The packer counted chunk and fact lines, not the headings, the newlines between lines, or the `Facts:` and `Conversation excerpts` headings. The model saw up to 19 tokens more than the budget. At 1024 tokens the context was over budget on 113/150 graph, 92/150 hybrid and 84/150 dense questions, by at most 15 tokens | Every arm lost a little. Graph minus hybrid went from +7.8 / +12.1 / +6.4 pp to +11.3 / +11.3 / +5.0 pp at 512 / 1024 / 2048 tokens |
| Restated values and planned changes (`119a533`) | After A, A, B on an exclusive relation, only the second A was closed. `latest()` promoted a successor the agent knew of even if its validity had not started | None. Test stores hold 6 restated-value groups and none is followed by a change. One test question (and one dev question) has a known successor that starts after the question date, and no score changed |
| Filter by date before truncating (`331a701`) | The question-date and known-time filters ran after the 200-candidate cut and the per-entity expansion cap, so later turns could take slots | None: no test or dev haystack has a session after its question's day |
| Every chunk of a fact's source turn (`3b8c3d5`) | Only the first chunk of a long source turn was ranked | None: 61 of 5,146 test facts come from multi-chunk turns, and no packed context changed |

All four were kept: each fixes behaviour that is wrong in general, even where this data does not
exercise it. Each has a regression test. The `hybrid+userboost` control (below) was also added after
the first test run.

QA was rerun with all four fixes (`results/qa_test.json`). The first-run QA file is kept as
`results/qa_test_first_run.json`, and its `meta.budget_counting` says how its budget was counted.
On the 68 answerable questions, graph minus hybrid went from −1.5 pp (2 won, 3 lost) to +1.5 pp
(4 won, 3 lost). QA for the `hybrid+userboost` control was started next, but the judge model's
free-tier daily quota ran out after 6 of the 71 questions. No QA number is reported for it.

The git history was rewritten once to correct the author name on every commit (trees unchanged).
Commit ids in this repository are the rewritten ones, including the `commit` field of
`results/tuning_dev.json` (first recorded as `eb5f2bd`).

## Data

[LongMemEval](https://github.com/xiaowu0162/longmemeval), cleaned release, S variant
(`longmemeval_s_cleaned.json`): 500 questions, each with its own haystack of about 50 chat sessions
(about 115k tokens, per the dataset paper), most of them distractor sessions. Each haystack is
treated as one user's history and gets its own memory store. Distractor sessions are kept. Licence
and citation: [NOTICE](../NOTICE).

- `recallgraph ingest` writes the memory input (questions, dates, sessions) and the gold evidence to
  separate files. The `has_answer` turn flags and the dataset's session ids (which reveal evidence
  sessions by name, e.g. `answer_...`) are dropped from the memory input; sessions are relabelled
  S01, S02, ... in date order. Only the scorer reads `gold.json`.
- Split: by question, fixed by a seeded hash of the question id (20% dev). Slices are the first n
  questions of each split in a seeded order: `dev:30` and `test:150`. Extraction runs in that order,
  so if a quota stops it, what is done is still a prefix of the seeded order. The split's hash is
  `split_sha256` in `results/audit.json` and in every results file's `meta`.
- **Split hygiene.** The split is by question id, and 30 base questions have an `_abs` (abstention)
  variant. 4 of these families have members on both sides of the split. 3 of their members are in
  `test:150` (`29f2956b_abs`, `80ec1f4f`, `6aeb4375`). `29f2956b_abs` shares its family with a
  `dev:30` question used for tuning. `6aeb4375` is a QA test question whose `_abs` twin was a
  judge-calibration case. The split was not changed, since that would need re-tuning. Instead,
  `results/audit.json` (`sensitivity_without_crossing_families`) recomputes the headline
  differences without those 3 test questions; the README reports them.
- Memory cut-off: the agent may use turns and facts recorded up to the end of the question's
  calendar day. Day granularity is needed because 43 LongMemEval-S questions (42
  temporal-reasoning, 1 knowledge-update) have an evidence turn in a session timestamped later on
  the question's own calendar day. One more has such an evidence session without an evidence turn
  in it (44 by sessions; `same_day_evidence` in `results/audit.json`). A cut-off at the exact
  minute would remove their evidence.

## Memory

- Chunks: one per turn; turns over 200 tokens are split at sentence ends into pieces of at most
  200 tokens. Tokens are counted with tiktoken `cl100k_base` everywhere, including the
  `[S07.3 | 2023-05-20 | user]` header each chunk carries in the context.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, mean pooling, unit length,
  inputs truncated at 256 tokens), run with onnxruntime on CPU, cached on disk by content hash. All
  reported results use this backend. An Ollama backend exists but caches under its own keys, and its
  vectors were not checked against these.
- BM25: SQLite FTS5 (`porter unicode61` tokenizer); the query is its non-stopword terms joined by OR.
- Vectors: sqlite-vec `vec0` tables, cosine distance, exact KNN.
- Facts: an LLM reads the user turns of a batch of sessions (each turn cut to 400 tokens; batches up
  to 20k tokens, so usually one request per history) and returns
  `(turn, subject, relation, object, valid_from, valid_to, exclusive)`. Entity resolution is string
  normalisation (first-person words map to `user`; lowercase; leading determiners dropped; crude
  singular). Relation names are compared as sorted word sets, so `personal_best_5k` and
  `5k_personal_best` are one relation. Assistant turns are not sent to the extractor (cost); facts
  only the assistant stated reach the graph arm through its hybrid seeds. In the test slice, 245 of
  the 260 gold evidence turns (94.2%) are user turns (`gold_roles` in `results/audit.json`).
- **The extraction prompt (`v4`) contains dev data.** Its examples were written while looking at dev
  questions. "triple what the user paid" is the gold answer of `dev:30` question `b86304ba`. "7
  shirts" and "Costa Rica trip" come from the evidence turn of `dev:30` question `af8d2e46` (gold
  answer 7). "$350" occurs in an evidence turn of `dev:30` question `7e974930`. Two of these values
  also occur in test haystacks: "$350" in evidence turns of test questions, including `3fe836c9`
  in `test:150`, and "27:12" in an evidence turn of test question `6a1eabeb` (not in `test:150`).
  This leak favours the graph arm on dev, which makes the dev tuning more optimistic.
- Supersession: a fact on an `exclusive` relation is superseded by the first later fact in valid
  time on the same (subject, relation) with a different object. Restating the same value does not
  supersede, and after A, A, B both A facts end when B starts. The link is an edge with its own
  `recorded_at`, so "what did the agent believe at time K" counts only edges recorded by K. Edges are
  only ever added. The latest-valid-fact rule follows edges known at the question date to the
  newest fact whose validity has started by then.

## Retrieval arms (equal budget)

Every arm returns chunks packed greedily in rank order into the same token budget (512, 1024 and
2048 tokens); a chunk that does not fit is skipped and smaller ones after it may still fit. Packed
chunks are shown in date order. **The budget counts the whole rendered context**: the
`Conversation excerpts (oldest first):` heading, the newline before each excerpt and, for the graph
arm, the `Facts:` heading, its lines and the blank line after it. A final exact count drops the
lowest-ranked chunk if BPE merges at the joins push the total over the budget, so
`count_tokens(context) <= budget` always holds (tested). Before this fix, headings and separators
were not counted (see above).

All candidate lists are filtered to what was known on the question's day before they are cut.

- dense: cosine similarity, top 200 candidates.
- hybrid: reciprocal-rank fusion (k = 60) of BM25 and dense.
- **hybrid+userboost** (control, no LLM): hybrid with the fused score of user-turn chunks multiplied by
  a factor. The factor was picked on `dev:30` from {1, 1.25, 1.5, 2, 3, 5, 10, 100}, with the
  objective used to tune the graph arm (all-gold recall averaged over the three budgets; ties go to
  the smaller factor): 2.0, objective 0.920 (`results/userboost_dev.json`). On the same objective
  hybrid scores 0.759 and the tuned graph arm 0.897. This control asks whether the graph arm's gain
  comes from its facts and graph, or only from favouring user turns, which is where the extractor
  looks and where almost all gold evidence is.
- graph: hybrid, fused (RRF, weight `fact_weight`) with the source turns of a fact ranking built from
  (a) facts extracted from the top `seed_chunks` hybrid chunks, (b) the top `fact_k` facts by BM25 +
  dense over fact text, (c) for the first `seed_facts` of those, up to `expand_cap` facts per shared
  entity (one hop, skipping entities with more than `max_degree` facts), and (d) the
  latest-valid-fact rule: each superseded fact pulls its newest successor (as known and valid at
  question time) in ahead of it. Every chunk of each fact's source turn joins the ranking. A facts
  block (subject, relation, object, validity interval, when learned, source turn, "superseded"
  mark) takes up to 15% of the budget. This share was fixed before any results were seen. Facts are
  not evidence turns, so the block can only lower the graph arm's recall; the ablation
  `graph:no-facts-block` shows the cost.
- Caps were tuned on dev only (grid in `evaluate.TUNING_GRID`, 162 settings; objective: all-gold
  recall averaged over the three budgets) and frozen for test. Chosen (`results/tuning_dev.json`):
  `seed_chunks=10, fact_k=0, seed_facts=10, expand_cap=4, max_degree=1000, fact_weight=0.5,
  fact_frac=0.15`. **The margin was thin**: the chosen setting scored 0.897, and eight others tied at
  0.885, a difference of one dev question at one budget. Hybrid scored 0.759. Ties are broken by grid
  order. The grid and the frozen caps are hashed in `results/audit.json` (`tuning_config`).
- **What the tuned graph arm does.** `fact_k=0` turns off direct fact search, and `max_degree=1000`
  turns off hub skipping. Almost every fact has `user` as its subject, so expanding through `user`
  adds the four user facts closest to the question by embedding similarity. In practice the
  expansion is mostly a similarity search over the user's facts, seeded from the hybrid hits, not a
  walk along specific relations. Each fact's other entity adds up to four more facts.
- Ablations on test reuse those caps with one change each: `graph:no-facts-block` (`fact_frac=0`)
  and `graph:no-expansion` (`expand_cap=0`).

## Headline 1: retrieval recall at a budget (no LLM in the scoring)

All-gold-evidence recall: a question scores 1 if every gold evidence turn (`has_answer`) has at least
one chunk in the packed context, else 0. Questions without evidence turns (most abstention
questions) are not scored. The difference between arms is paired by question; 95% intervals are
percentile bootstrap over questions (10,000 resamples, seed 0). The extraction LLM shapes what the
graph arm can find, but no LLM decides whether a question scores.

Only the arm-versus-baseline differences at the three budgets were planned. **The per-category
slices and the ablations are exploratory**: many comparisons on small groups, with no correction for
multiple comparisons. Read their intervals as descriptive.

## Headline 2: QA accuracy

The LangGraph agent (retrieve, then answer with citations, or abstain when nothing was retrieved)
answers each knowledge-update and temporal-reasoning question in the test slice with the dense,
hybrid and graph arms at a 2048-token budget (the control arm's QA did not finish; see above). A different model judges each answer yes/no against the gold answer, with
LongMemEval's criteria (rewritten in our words; see `judge.py`). Undecided verdicts count as wrong.

**How far to trust the judge is not measured.** As a sanity check, the judge was run on 50
constructed cases from dev knowledge-update and temporal-reasoning questions whose labels are known
by construction: the gold answer restated (correct), another question's gold answer (wrong), "I
don't know" on an abstention question (correct) and a made-up answer on one (wrong)
(`results/judge_calibration.json`). It labelled all 50 as constructed. These cases are far easier
than real answers, so this says nothing about its accuracy on them. For that,
`results/judge_audit_sheet.csv` lists every test question where the judge scored graph and hybrid
differently (both answers), plus a seeded random sample of other answers: 30 cases, each with the
question, gold answer, answer and verdict, and an empty `human_label` column for grading by hand.
It has not been graded yet.

## Models

| Role | Model (pinned id) | Provider |
|---|---|---|
| Fact extraction | `gemini-3.5-flash-lite` | Google AI Studio, free tier, `reasoning_effort: minimal`, temperature 0 |
| Answering | `gemini-3.1-flash-lite` | same |
| Judge | `gemini-3.5-flash-lite` | same |
| Embeddings | `all-MiniLM-L6-v2` | local, onnxruntime |

Model ids are the ones the Google AI Studio OpenAI-compatible endpoint accepted on 2026-12-16. Every
request and response is cached under `data/cache/llm` by a hash of its content; `results/*.json`
record the model ids, the git commit, the split hash and the tuned caps in their `meta` block.

## As run (2026-12-16)

- Slices: `dev:30` (29 scored for retrieval) and `test:150` (141 scored for retrieval; the other 9
  have no evidence turns). QA: the 71 knowledge-update and temporal-reasoning questions in
  `test:150` (68 answerable, 3 abstention).
- Budgets: 512, 1024 and 2048 tokens for retrieval, and 2048 tokens for QA.
- Extraction: 180 requests (one per history) with prompt `v4` to `gemini-3.5-flash-lite`, using
  2,778,431 prompt tokens and 440,708 completion tokens (3,219,139 in all). These are summed from
  the cached responses (`extraction_usage` in `results/audit.json`). No request failed. The
  baselines spend no LLM tokens before answering.
- Machine: Apple M1, 16 GB, shared with other jobs. Embeddings were computed on CPU with 4 threads.
- If IPv6 connections stall on your network, set `RECALLGRAPH_IPV4=1`.
- **The LlamaIndex cross-check read test gold early.** It compares the dense arm with a stock
  LlamaIndex retriever, and its first run scored all-gold recall on test questions. That result was
  committed (`d2f81ab`) before the tuning result (`e6de72a`). It looked only at dense against
  LlamaIndex (no graph arm, no tuning), but it is still a look at test gold before the caps were
  frozen in git. It was rerun after the packer fix (`results/llamaindex_crosscheck.json`), with the
  same agreement as the first run.
- Earlier attempts that did not produce reported numbers:
  - An extraction pilot with prompt `v3` on dev questions only. Gold detail facts were often missing,
    so the graph arm lost to hybrid at 512 tokens. That led to prompt `v4` and a wider grid.
  - Extraction with `gemini-3-flash`, stopped by its 20-requests-per-day free-tier limit.
  - Extraction with a local Ollama model, too slow on the shared machine.
