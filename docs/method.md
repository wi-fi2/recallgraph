# Method

This page says exactly what was measured and how, so the numbers in the README can be checked and
reproduced (`scripts/run_eval.sh`).

## Data

[LongMemEval](https://github.com/xiaowu0162/longmemeval), cleaned release, S variant
(`longmemeval_s_cleaned.json`): 500 questions, each with its own haystack of about 50 chat sessions
(about 115k tokens), most of them distractor sessions. Each haystack is treated as one user's history
and gets its own memory store. Distractor sessions are kept.

- `recallgraph ingest` writes the memory input (questions, dates, sessions) and the gold evidence to
  separate files. The `has_answer` turn flags and the dataset's session ids (which reveal evidence
  sessions by name, e.g. `answer_...`) are dropped from the memory input; sessions are relabelled
  S01, S02, ... in date order. Only the scorer reads `gold.json`.
- Split: by question, fixed by a seeded hash of the question id (20% dev). Slices are the first n
  questions of each split in a seeded order: `dev:30` and `test:150`. Extraction runs in that order,
  so if a quota stops it, what is done is still a prefix of the seeded order.
- Memory cut-off: the agent may use turns and facts recorded up to the end of the question's
  calendar day. Day granularity is needed because 43 LongMemEval-S questions (42 temporal-reasoning,
  1 knowledge-update) have evidence sessions timestamped later on the question's own calendar day (up
  to 23 hours after the question's time); a cut-off at the exact minute would remove their evidence.

## Memory

- Chunks: one per turn; turns over 200 tokens are split at sentence ends into pieces of at most
  200 tokens. Tokens are counted with tiktoken `cl100k_base` everywhere, including the
  `[S07.3 | 2023-05-20 | user]` header each chunk carries in the context.
- Embeddings: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, mean pooling, unit length,
  inputs truncated at 256 tokens), run with onnxruntime on CPU, cached on disk by content hash.
  The Ollama build of the same model (`all-minilm`) gives the same vectors (cosine ≥ 0.99999 on the
  four texts checked, including one truncated at 256 tokens), so either backend may fill the cache.
- BM25: SQLite FTS5 (`porter unicode61` tokenizer); the query is its non-stopword terms joined by OR.
- Vectors: sqlite-vec `vec0` tables, cosine distance, exact KNN.
- Facts: an LLM reads the user turns of a batch of sessions (each turn cut to 400 tokens; batches up
  to 20k tokens, so usually one request per history) and returns
  `(turn, subject, relation, object, valid_from, valid_to, exclusive)`. Entity resolution is string
  normalisation (first-person words map to `user`; lowercase; leading determiners dropped; crude
  singular). Relation names are compared as sorted word sets, so `personal_best_5k` and
  `5k_personal_best` are one relation. Assistant turns are not sent to the extractor (cost); facts
  only the assistant stated reach the graph arm through its hybrid seeds.
- Supersession: inserting a fact on an `exclusive` relation links it to its immediate predecessor and
  successor in valid time on the same (subject, relation) with a different object. The link is an
  edge with its own `recorded_at`, so "what did the agent believe at time K" counts only edges
  recorded by K. Restating the same value does not supersede.

## Retrieval arms (equal budget)

Every arm returns chunks packed greedily in rank order into the same token budget (512, 1024 and
2048 tokens); a chunk that does not fit is skipped and smaller ones after it may still fit. Packed
chunks are shown in date order.

- dense: cosine similarity, top 200 candidates.
- hybrid: reciprocal-rank fusion (k = 60) of BM25 and dense.
- graph: hybrid, fused (RRF, weight `fact_weight`) with the source turns of a fact ranking built from
  (a) facts extracted from the top `seed_chunks` hybrid chunks, (b) the top `fact_k` facts by BM25 +
  dense over fact text, (c) for the first `seed_facts` of those, up to `expand_cap` facts per shared
  entity (one hop, skipping entities with more than `max_degree` facts), and (d) the
  latest-valid-fact rule: each superseded fact pulls its newest successor (as known at question time)
  in ahead of it. A facts block (subject, relation, object, validity interval, when learned, source
  turn, "superseded" mark) takes up to 15% of the budget. This share was fixed before any results
  were seen and counts against the budget like any chunk, but facts are not evidence turns, so it
  can only lower the graph arm's recall. The ablation `graph:no-facts-block` shows the cost.
- Caps were tuned on dev only (grid in `evaluate.TUNING_GRID`, objective: all-gold recall averaged
  over the three budgets) and frozen for test.

## Headline 1: retrieval recall at a budget (no LLM in the scoring)

All-gold-evidence recall: a question scores 1 if every gold evidence turn (`has_answer`) has at least
one chunk in the packed context, else 0. Questions without evidence turns (most abstention
questions) are not scored. The difference between arms is paired by question; 95% intervals are
percentile bootstrap over questions (10,000 resamples, seed 0). The extraction LLM shapes what the
graph arm can find, but no LLM decides whether a question scores.

## Headline 2: QA accuracy

The LangGraph agent (retrieve, then answer with citations, or abstain when nothing was retrieved)
answers each knowledge-update and temporal-reasoning question in the test slice with each arm at a
2048-token budget. A different model judges each answer yes/no against the gold answer, with
LongMemEval's criteria (rewritten in our words; see `judge.py`). Undecided verdicts count as wrong.

The judge's agreement is measured on 50 cases from dev questions whose labels are known by
construction and can be checked by a person at a glance: the gold answer restated (correct), another
question's gold answer (wrong), "I don't know" on an abstention question (correct) and a made-up
answer on one (wrong). These are easier than real answers, so the agreement is an upper bound on
the judge's reliability on real outputs, not an estimate of it.

## Models

| Role | Model (pinned id) | Provider |
|---|---|---|
| Fact extraction | `gemini-3.5-flash-lite` | Google AI Studio, free tier, `reasoning_effort: minimal`, temperature 0 |
| Answering | `gemini-3.1-flash-lite` | same |
| Judge | `gemini-3.1-flash-lite-preview` | same |
| Embeddings | `all-MiniLM-L6-v2` | local, onnxruntime |
