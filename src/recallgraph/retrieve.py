"""Three retrieval arms packed to the same token budget.

- dense: cosine similarity of chunk embeddings to the question.
- hybrid: reciprocal-rank fusion (RRF) of FTS5 BM25 and dense.
- graph: hybrid seeds, plus facts found by BM25 + dense over fact text and facts extracted from the
  seed turns; a capped 1-hop expansion over shared entities; and the latest-valid-fact rule (a
  superseded fact pulls in its newest successor ahead of it). The facts' source turns are fused
  with the hybrid ranking, and a short facts block (dates, validity, supersession) takes a fixed
  share of the budget. The facts block counts against the budget like any chunk.

All arms render the same way: the packed chunks in date order. Packing is greedy in rank order;
a chunk that does not fit is skipped and smaller ones after it may still fit.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .ingest import count_tokens
from .store import Store, norm_time

ARMS = ("dense", "hybrid", "graph")
RRF_K = 60
CANDIDATES = 200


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
    tokens: int = 0
    context: str = ""
    turn_ids: list[str] = field(default_factory=list)  # turns with at least one packed chunk
    current: dict[int, bool] = field(default_factory=dict)  # fact id -> valid at query time


def rrf(lists: list[list[int]], weights: list[float] | None = None, k: int = RRF_K) -> list[int]:
    weights = weights or [1.0] * len(lists)
    score: dict[int, float] = {}
    for lst, w in zip(lists, weights):
        for rank, item in enumerate(lst):
            score[item] = score.get(item, 0.0) + w / (k + rank + 1)
    return sorted(score, key=lambda i: (-score[i], i))


def day_end(t: str | None) -> str | None:
    """The end of t's calendar day. Memory cut-offs are by day: in LongMemEval-S, 43 questions have
    evidence sessions timestamped a few hours after the question on the same day."""
    t = norm_time(t)
    return f"{t[:10]}T23:59" if t else None


def pack_chunks(store: Store, ranking: list[int], budget: int, used: int = 0) -> tuple[list[int], int]:
    """Greedy packing in rank order: skip a chunk that does not fit, keep trying smaller ones."""
    packed = []
    for rowid in ranking:
        n = store.chunk_tokens(rowid)
        if used + n > budget:
            continue
        used += n
        packed.append(rowid)
        if budget - used < 8:
            break
    return packed, used


class Retriever:
    def __init__(self, store: Store, embed, params: GraphParams | None = None):
        self.store = store
        self.embed = embed  # list[str] -> np.ndarray
        self.params = params or GraphParams()

    def _qvec(self, query: str) -> np.ndarray:
        return self.embed([query])[0]

    def dense(self, query: str, qvec=None) -> list[int]:
        return [i for i, _ in self.store.dense_chunks(self._qvec(query) if qvec is None else qvec, CANDIDATES)]

    def hybrid(self, query: str, qvec=None) -> list[int]:
        bm = [i for i, _ in self.store.bm25_chunks(query, CANDIDATES)]
        return rrf([bm, self.dense(query, qvec)])

    def graph_rank(self, query: str, as_of: str | None, qvec=None) -> tuple[list[int], list[int]]:
        """(chunk ranking, fact ranking) for the graph arm."""
        p, st = self.params, self.store
        qvec = self._qvec(query) if qvec is None else qvec
        hyb = self.hybrid(query, qvec)
        direct = rrf([[i for i, _ in st.bm25_facts(query, p.fact_k)], [i for i, _ in st.dense_facts(qvec, p.fact_k)]])
        from_seeds: list[int] = []
        for rowid in hyb[: p.seed_chunks]:
            for f in st.facts_of_turn(st.chunk(rowid).turn_id):
                if f not in from_seeds:
                    from_seeds.append(f)
        seeds = rrf([direct, from_seeds])
        facts: list[int] = []
        for f in seeds[: p.seed_facts]:
            for g in [f, *st.neighbours(f, p.expand_cap, qvec, p.max_degree)]:
                if g not in facts:
                    facts.append(g)
        facts += [f for f in seeds[p.seed_facts :] if f not in facts]
        known = norm_time(as_of)
        if known:  # the agent cannot use what it learned after the question was asked
            facts = [f for f in facts if st.fact(f).recorded_at <= known]
        ordered: list[int] = []
        for f in facts:  # latest-valid-fact rule: the newest successor goes first
            newest = st.latest(f, as_of)
            for g in (newest, f):
                if g not in ordered:
                    ordered.append(g)
        fact_chunks: list[int] = []
        for f in ordered:
            ids = st.chunks_of_turn(st.fact(f).source_turn)
            if ids and ids[0] not in fact_chunks:
                fact_chunks.append(ids[0])
        return rrf([hyb, fact_chunks], [1.0, p.fact_weight]), ordered

    def fact_line(self, fid: int, as_of: str | None) -> str:
        f = self.store.fact(fid)
        end = self.store.valid_to(fid, as_of)
        status = "" if end is None or (as_of and end > as_of) else " | superseded"
        return f"- {f.text} | valid {f.valid_from[:10]} to {end[:10] if end else 'now'} | learned {f.recorded_at[:10]} | {f.source_turn}{status}"

    def retrieve(self, arm: str, query: str, budget: int, as_of: str | None = None) -> Retrieved:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}")
        qvec = self._qvec(query)
        as_of = day_end(as_of)
        facts: list[int] = []
        if arm == "dense":
            ranking = self.dense(query, qvec)
        elif arm == "hybrid":
            ranking = self.hybrid(query, qvec)
        else:
            ranking, facts = self.graph_rank(query, as_of, qvec)
        if as_of:  # turns from after the question's day are not memory yet
            ranking = [r for r in ranking if self.store.chunk(r).date <= as_of]
        out = Retrieved(arm, budget)
        used = 0
        fact_lines = []
        if facts and self.params.fact_frac > 0:
            fact_budget = int(budget * self.params.fact_frac)
            for f in facts:
                line = self.fact_line(f, as_of)
                n = count_tokens(line)
                if used + n > fact_budget:
                    continue
                used += n
                fact_lines.append(line)
                out.fact_ids.append(f)
                end = self.store.valid_to(f, as_of)
                out.current[f] = end is None or (as_of is not None and end > as_of)
        out.chunk_ids, used = pack_chunks(self.store, ranking, budget, used)
        chunks = sorted((self.store.chunk(r) for r in out.chunk_ids), key=lambda c: (c.date, c.session, int(c.turn_id.split(".")[1]), c.part))
        out.turn_ids = list(dict.fromkeys(c.turn_id for c in chunks))
        out.tokens = used
        parts = []
        if fact_lines:
            parts.append("Facts:\n" + "\n".join(fact_lines))
        parts.append("Conversation excerpts (oldest first):\n" + "\n".join(c.render() for c in chunks))
        out.context = "\n\n".join(parts)
        return out
