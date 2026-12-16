"""Three retrieval arms packed to the same token budget.

- dense: cosine similarity of chunk embeddings to the question.
- hybrid: reciprocal-rank fusion (RRF) of FTS5 BM25 and dense.
- hybrid+userboost: hybrid with the fused score of user-turn chunks multiplied by `user_boost`. A
  control with no LLM: the extractor reads only user turns, and most gold evidence is in user turns.
- graph: hybrid seeds, plus facts found by BM25 + dense over fact text and facts extracted from the
  seed turns; a capped 1-hop expansion over shared entities; and the latest-valid-fact rule (a
  superseded fact pulls in its newest successor ahead of it). The facts' source turns are fused
  with the hybrid ranking, and a short facts block (dates, validity, supersession) takes a fixed
  share of the budget.

All arms render the same way: the packed chunks in date order under one heading, after the facts
block if there is one. The budget counts the whole rendered context (headings, separators and the
facts block included), so `count_tokens(context) <= budget` always holds. Packing is greedy in rank
order; a chunk that does not fit is skipped and smaller ones after it may still fit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .ingest import count_tokens
from .store import Store, norm_time

ARMS = ("dense", "hybrid", "graph")  # the demo's arms
CONTROL_ARMS = ("hybrid+userboost",)  # evaluation-only controls
RRF_K = 60
CANDIDATES = 200
BUDGET_COUNTING = "whole rendered context: headings, separators, facts block and excerpts (tiktoken cl100k_base)"
FACTS_HEADER = "Facts:"
CHUNKS_HEADER = "Conversation excerpts (oldest first):"


@dataclass
class GraphParams:
    seed_chunks: int = 10  # hybrid top chunks whose facts seed the graph
    fact_k: int = 20  # facts retrieved directly by BM25 + dense over fact text
    seed_facts: int = 10  # seed facts expanded by one hop
    expand_cap: int = 3  # neighbours kept per entity
    max_degree: int = 40  # entities with more facts than this are not expanded through (hubs)
    fact_weight: float = 1.0  # RRF weight of the fact-derived turn ranking against hybrid
    fact_frac: float = 0.15  # share of the budget for the facts block (fixed by design, not tuned)

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Retrieved:
    arm: str
    budget: int
    chunk_ids: list[int] = field(default_factory=list)  # packed chunk rowids, rank order
    fact_ids: list[int] = field(default_factory=list)  # packed facts (graph arm)
    tokens: int = 0  # tokens of the whole rendered context
    context: str = ""
    turn_ids: list[str] = field(default_factory=list)  # turns with at least one packed chunk
    current: dict[int, bool] = field(default_factory=dict)  # fact id -> valid at query time


def rrf_scores(lists: list[list[int]], weights: list[float] | None = None, k: int = RRF_K) -> dict[int, float]:
    weights = weights or [1.0] * len(lists)
    score: dict[int, float] = {}
    for lst, w in zip(lists, weights):
        for rank, item in enumerate(lst):
            score[item] = score.get(item, 0.0) + w / (k + rank + 1)
    return score


def rrf(lists: list[list[int]], weights: list[float] | None = None, k: int = RRF_K) -> list[int]:
    score = rrf_scores(lists, weights, k)
    return sorted(score, key=lambda i: (-score[i], i))


def day_end(t: str | None) -> str | None:
    """The end of t's calendar day. Memory cut-offs are by day: in LongMemEval-S, 43 questions have
    evidence sessions timestamped later on the question's own day."""
    t = norm_time(t)
    return f"{t[:10]}T23:59" if t else None


def pack_chunks(store: Store, ranking: list[int], budget: int, used: int = 0) -> tuple[list[int], int]:
    """Greedy packing in rank order: skip a chunk that does not fit, keep trying smaller ones.

    Each chunk costs its rendered tokens plus one for the newline that joins it to the context.
    """
    packed = []
    for rowid in ranking:
        n = store.chunk_tokens(rowid) + 1
        if used + n > budget:
            continue
        used += n
        packed.append(rowid)
        if budget - used < 8:
            break
    return packed, used


def render_context(fact_lines: list[str], chunks: list) -> str:
    parts = []
    if fact_lines:
        parts.append(FACTS_HEADER + "\n" + "\n".join(fact_lines))
    parts.append(CHUNKS_HEADER + "\n" + "\n".join(c.render() for c in chunks))
    return "\n\n".join(parts)


def _date_order(store: Store, rowids: list[int]) -> list:
    return sorted((store.chunk(r) for r in rowids), key=lambda c: (c.date, c.session, int(c.turn_id.split(".")[1]), c.part))


class Retriever:
    def __init__(self, store: Store, embed, params: GraphParams | None = None, user_boost: float = 1.0):
        self.store = store
        self.embed = embed  # list[str] -> np.ndarray
        self.params = params or GraphParams()
        self.user_boost = user_boost  # for the hybrid+userboost control

    def _qvec(self, query: str) -> np.ndarray:
        return self.embed([query])[0]

    def dense(self, query: str, qvec=None, as_of: str | None = None) -> list[int]:
        qvec = self._qvec(query) if qvec is None else qvec
        return [i for i, _ in self.store.dense_chunks(qvec, CANDIDATES, as_of)]

    def hybrid(self, query: str, qvec=None, as_of: str | None = None) -> list[int]:
        bm = [i for i, _ in self.store.bm25_chunks(query, CANDIDATES, as_of)]
        return rrf([bm, self.dense(query, qvec, as_of)])

    def hybrid_userboost(self, query: str, qvec=None, as_of: str | None = None) -> list[int]:
        bm = [i for i, _ in self.store.bm25_chunks(query, CANDIDATES, as_of)]
        score = rrf_scores([bm, self.dense(query, qvec, as_of)])
        users = self.store.user_chunks(list(score))
        boosted = {i: s * (self.user_boost if i in users else 1.0) for i, s in score.items()}
        return sorted(boosted, key=lambda i: (-boosted[i], i))

    def graph_rank(self, query: str, as_of: str | None, qvec=None) -> tuple[list[int], list[int]]:
        """(chunk ranking, fact ranking) for the graph arm.

        Every candidate list is cut to what was known at `as_of` before it is truncated, so turns and
        facts from after the question never take a seed or expansion slot.
        """
        p, st = self.params, self.store
        qvec = self._qvec(query) if qvec is None else qvec
        hyb = self.hybrid(query, qvec, as_of)
        direct = rrf([[i for i, _ in st.bm25_facts(query, p.fact_k, as_of)], [i for i, _ in st.dense_facts(qvec, p.fact_k, as_of)]])
        from_seeds: list[int] = []
        for rowid in hyb[: p.seed_chunks]:
            for f in st.facts_of_turn(st.chunk(rowid).turn_id):
                if f not in from_seeds:
                    from_seeds.append(f)
        seeds = rrf([direct, from_seeds])
        facts: list[int] = []
        for f in seeds[: p.seed_facts]:
            for g in [f, *st.neighbours(f, p.expand_cap, qvec, p.max_degree, as_of)]:
                if g not in facts:
                    facts.append(g)
        facts += [f for f in seeds[p.seed_facts :] if f not in facts]
        ordered: list[int] = []
        for f in facts:  # latest-valid-fact rule: the newest successor goes first
            newest = st.latest(f, as_of)
            for g in (newest, f):
                if g not in ordered:
                    ordered.append(g)
        return rrf([hyb, self.source_chunks(ordered)], [1.0, p.fact_weight]), ordered

    def source_chunks(self, fact_ids: list[int]) -> list[int]:
        """The facts' source turns as a chunk ranking: every chunk of each turn, since the fact may sit
        in any part of a long turn."""
        out: list[int] = []
        for f in fact_ids:
            for rowid in self.store.chunks_of_turn(self.store.fact(f).source_turn):
                if rowid not in out:
                    out.append(rowid)
        return out

    def fact_line(self, fid: int, as_of: str | None) -> str:
        f = self.store.fact(fid)
        end = self.store.valid_to(fid, as_of)
        status = "" if end is None or (as_of and end > as_of) else " | superseded"
        return f"- {f.text} | valid {f.valid_from[:10]} to {end[:10] if end else 'now'} | learned {f.recorded_at[:10]} | {f.source_turn}{status}"

    def retrieve(self, arm: str, query: str, budget: int, as_of: str | None = None) -> Retrieved:
        if arm not in ARMS + CONTROL_ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        qvec = self._qvec(query)
        as_of = day_end(as_of)
        facts: list[int] = []
        # Turns and facts from after the question's day are not memory yet; every candidate list is
        # filtered by date before it is cut.
        if arm == "dense":
            ranking = self.dense(query, qvec, as_of)
        elif arm == "hybrid":
            ranking = self.hybrid(query, qvec, as_of)
        elif arm == "hybrid+userboost":
            ranking = self.hybrid_userboost(query, qvec, as_of)
        else:
            ranking, facts = self.graph_rank(query, as_of, qvec)
        return self.pack(arm, ranking, facts, budget, as_of)

    def pack(self, arm: str, ranking: list[int], facts: list[int], budget: int, as_of: str | None = None) -> Retrieved:
        """Pack a chunk ranking (and, for the graph arm, a fact ranking) into the budget and render it."""
        out = Retrieved(arm, budget)
        used = count_tokens(CHUNKS_HEADER + "\n")
        fact_lines: list[str] = []
        if facts and self.params.fact_frac > 0:
            fact_budget = int(budget * self.params.fact_frac)
            fact_used = count_tokens(FACTS_HEADER + "\n") + 1  # the heading and the blank line after the block
            for f in facts:
                line = self.fact_line(f, as_of)
                n = count_tokens(line) + 1
                if fact_used + n > fact_budget:
                    continue
                fact_used += n
                fact_lines.append(line)
                out.fact_ids.append(f)
                end = self.store.valid_to(f, as_of)
                out.current[f] = end is None or (as_of is not None and end > as_of)
            if fact_lines:
                used += fact_used
        out.chunk_ids, used = pack_chunks(self.store, ranking, budget, used)
        context = render_context(fact_lines, _date_order(self.store, out.chunk_ids))
        # The per-item counts are additive up to BPE merges at the joins; the exact count decides.
        while count_tokens(context) > budget and (out.chunk_ids or fact_lines):
            if out.chunk_ids:
                out.chunk_ids.pop()  # the lowest-ranked packed chunk
            else:
                fact_lines.pop()
                out.current.pop(out.fact_ids.pop(), None)
            context = render_context(fact_lines, _date_order(self.store, out.chunk_ids))
        chunks = _date_order(self.store, out.chunk_ids)
        out.turn_ids = list(dict.fromkeys(c.turn_id for c in chunks))
        out.context = context
        out.tokens = count_tokens(context)
        return out
