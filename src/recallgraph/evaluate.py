"""LongMemEval evaluation: retrieval recall at a token budget (no LLM in the scoring) and QA accuracy.

Each question's haystack is one user's history and gets its own memory store. Gold evidence is read
from gold.json here, in the scorer, and nowhere else.
"""

from __future__ import annotations

import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .data import Question, iter_questions, load_gold, question_index, seeded_order, split_of
from .embed import Embedder
from .extract import Extractor
from .ingest import chunk_sessions
from .memory import build_memory
from .metrics import all_gold_recall, bootstrap_mean, gold_fraction, paired_bootstrap
from .retrieve import ARMS, GraphParams, Retriever

BUDGETS = (512, 1024, 2048)


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def select(questions_path: str | Path, split: str, n: int | None, seed: int = 0, types: set[str] | None = None) -> list[str]:
    """The first n questions of a split in seeded order (optionally only some question types)."""
    idx = question_index(questions_path)
    qids = [r["qid"] for r in idx if split_of(r["qid"], seed) == split and (types is None or r["qtype"] in types)]
    order = seeded_order(qids, seed)
    return order[:n] if n else order


def run_extraction(questions_path, qids: list[str], extractor: Extractor, workers: int = 3, log=print) -> dict:
    """Extract facts for every session of the given questions (results land in the caches).

    Stops at the first exhausted daily quota (remaining questions are not attempted); a rerun resumes.
    """
    from .llm import QuotaExhausted

    t0, done, failed, stopped = time.time(), 0, [], None

    def one(q: Question):
        extractor.extract(q.sessions)
        return q.qid

    by_id = {q.qid: q for q in iter_questions(questions_path, set(qids))}
    with ThreadPoolExecutor(workers) as pool:  # submitted in qids order: a partial run covers a prefix of each slice
        futs = {pool.submit(one, by_id[q]): q for q in qids if q in by_id}
        for fut in as_completed(futs):
            try:
                fut.result()
                done += 1
            except QuotaExhausted as e:
                stopped = str(e)
                for f in futs:
                    f.cancel()
            except Exception as e:  # noqa: BLE001 - report and continue
                failed.append((futs[fut], repr(e)[:200]))
            if not fut.cancelled():
                log(f"extract {done + len(failed)}/{len(qids)} ok={done} failed={len(failed)} {time.time() - t0:.0f}s usage={extractor.llm.usage}")
    return {"done": done, "failed": failed, "stopped": stopped, "batch_failures": extractor.failures}


def extraction_ready(questions_path, qids: list[str], extractor: Extractor) -> tuple[list[str], list[str]]:
    """Split qids into those whose every session has a cached extraction and those that do not."""
    ok = {q.qid for q in iter_questions(questions_path, set(qids)) if all(extractor.is_cached(s) for s in q.sessions)}
    return [q for q in qids if q in ok], [q for q in qids if q not in ok]


def run_embedding(questions_path, qids: list[str], embedder: Embedder, log=print) -> None:
    t0 = time.time()
    for k, q in enumerate(iter_questions(questions_path, set(qids)), start=1):
        chunks = chunk_sessions(q.sessions)
        embedder.embed([c.text for c in chunks])
        log(f"embed {k}/{len(qids)} chunks={len(chunks)} {time.time() - t0:.0f}s")


def eval_retrieval(
    questions_path,
    gold_path,
    qids: list[str],
    embedder: Embedder,
    extractor: Extractor,
    budgets=BUDGETS,
    params: GraphParams | None = None,
    arms=ARMS,
    extra_graph: dict[str, GraphParams] | None = None,
    user_boost: float | None = None,
    log=print,
) -> list[dict]:
    """Per-question recall rows. `extra_graph` adds named graph-arm variants (ablations); `user_boost`
    adds the hybrid+userboost control."""
    gold = load_gold(gold_path)
    rows = []
    variants: dict[str, tuple[str, GraphParams | None]] = {}
    for a in arms:
        variants[a] = (a, params)
        if a == "hybrid" and user_boost is not None:
            variants["hybrid+userboost"] = ("hybrid+userboost", params)
    variants.update({name: ("graph", p) for name, p in (extra_graph or {}).items()})
    for k, q in enumerate(iter_questions(questions_path, set(qids)), start=1):
        g = gold[q.qid]["turns"]
        store = build_memory(q.sessions, embedder, extractor)
        row = {"qid": q.qid, "category": q.category, "qtype": q.qtype, "n_gold": len(g), "store": store.stats(), "arms": {}}
        for name, (arm, p) in variants.items():
            r = Retriever(store, embedder.embed, p or GraphParams(), user_boost=user_boost or 1.0)
            row["arms"][name] = {}
            for b in budgets:
                out = r.retrieve(arm, q.question, b, q.question_date)
                row["arms"][name][str(b)] = {
                    "all": all_gold_recall(out.turn_ids, g),
                    "frac": gold_fraction(out.turn_ids, g),
                    "tokens": out.tokens,
                    "chunks": len(out.chunk_ids),
                    "facts": len(out.fact_ids),
                }
        rows.append(row)
        if log:
            log(f"retrieval {k}/{len(qids)} {q.qid} {row['category']} store={row['store']}")
    return rows


def summarize_retrieval(rows: list[dict], budgets=BUDGETS, baseline_arms=("dense", "hybrid", "hybrid+userboost"), target="graph") -> dict:
    scored = [r for r in rows if r["n_gold"] > 0]
    arms = list(scored[0]["arms"]) if scored else []
    baseline_arms = [a for a in baseline_arms if a in arms]
    out = {"n_questions": len(rows), "n_scored": len(scored), "by_budget": {}}
    for b in map(str, budgets):
        sb = {"recall_all": {}, "paired": {}, "by_category": {}}
        for a in arms:
            m, lo, hi = bootstrap_mean([r["arms"][a][b]["all"] for r in scored])
            sb["recall_all"][a] = {
                "mean": m,
                "lo": lo,
                "hi": hi,
                "mean_tokens": sum(r["arms"][a][b]["tokens"] for r in scored) / max(1, len(scored)),
            }
        for base in baseline_arms:
            for t in [a for a in arms if a == target or a.startswith(target + ":")]:
                sb["paired"][f"{t} - {base}"] = paired_bootstrap(
                    [r["arms"][t][b]["all"] for r in scored], [r["arms"][base][b]["all"] for r in scored]
                )
        for cat in sorted({r["category"] for r in scored}):
            cr = [r for r in scored if r["category"] == cat]
            sb["by_category"][cat] = {"n": len(cr), **{a: sum(r["arms"][a][b]["all"] for r in cr) / len(cr) for a in arms}}
            for base in baseline_arms:
                if target in arms:
                    sb["by_category"][cat][f"{target} - {base}"] = paired_bootstrap(
                        [r["arms"][target][b]["all"] for r in cr], [r["arms"][base][b]["all"] for r in cr]
                    )
        out["by_budget"][b] = sb
    return out


def write_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False) + "\n")


def eval_qa(
    questions_path,
    qids: list[str],
    embedder: Embedder,
    extractor: Extractor,
    answer_llm,
    judge_llm,
    budget: int = 2048,
    params: GraphParams | None = None,
    arms=ARMS,
    user_boost: float | None = None,
    log=print,
) -> tuple[list[dict], str | None]:
    """Answer each question with each arm through the LangGraph agent, then judge it.

    Returns the rows and, if a provider quota ran out, the error that stopped the run (rows done so
    far are kept; a rerun resumes from the LLM cache).
    """
    from .agent import build_agent
    from .judge import judge
    from .llm import QuotaExhausted

    rows = []
    for k, q in enumerate(iter_questions(questions_path, set(qids)), start=1):
        store = build_memory(q.sessions, embedder, extractor)
        agent = build_agent(Retriever(store, embedder.embed, params or GraphParams(), user_boost=user_boost or 1.0), answer_llm)
        row = {"qid": q.qid, "category": q.category, "qtype": q.qtype, "question": q.question, "gold": q.answer, "arms": {}}
        try:
            for arm in arms:
                s = agent.invoke({"question": q.question, "today": q.question_date, "arm": arm, "budget": budget})
                verdict = judge(judge_llm, q.category, q.question, q.answer, s["answer"])
                row["arms"][arm] = {
                    "answer": s["answer"],
                    "correct": verdict,
                    "abstained": s["abstained"],
                    "citations": s["citations"],
                    "invalid_citations": s["invalid_citations"],
                    "context_turns": len(s.get("turn_ids", [])),
                    "context_facts": len(s.get("fact_ids", [])),
                }
        except QuotaExhausted as e:
            return rows, str(e)
        rows.append(row)
        if log:
            log(f"qa {k}/{len(qids)} {q.qid} {q.category} " + " ".join(f"{a}={row['arms'][a]['correct']}" for a in arms))
    return rows, None


def summarize_qa(rows: list[dict], baseline_arms=("dense", "hybrid", "hybrid+userboost"), target="graph") -> dict:
    arms = list(rows[0]["arms"]) if rows else []
    val = lambda r, a: 1.0 if r["arms"][a]["correct"] else 0.0  # an undecided verdict counts as wrong
    groups = {
        "knowledge-update + temporal-reasoning": [r for r in rows if r["category"] in ("knowledge-update", "temporal-reasoning")],
        "knowledge-update": [r for r in rows if r["category"] == "knowledge-update"],
        "temporal-reasoning": [r for r in rows if r["category"] == "temporal-reasoning"],
        "abstention": [r for r in rows if r["category"] == "abstention"],
    }
    out = {
        "n_questions": len(rows),
        "undecided_verdicts": sum(r["arms"][a]["correct"] is None for r in rows for a in arms),
        "groups": {},
    }
    for name, rs in groups.items():
        g = {"n": len(rs), "accuracy": {}, "paired": {}}
        for a in arms:
            m, lo, hi = bootstrap_mean([val(r, a) for r in rs])
            g["accuracy"][a] = {"mean": m, "lo": lo, "hi": hi}
        for base in baseline_arms:
            if target in arms and base in arms:
                g["paired"][f"{target} - {base}"] = paired_bootstrap([val(r, target) for r in rs], [val(r, base) for r in rs])
        out["groups"][name] = g
    return out


TUNING_GRID = {
    "seed_chunks": [3, 5, 10],
    "fact_k": [0, 10, 20],
    "expand_cap": [0, 2, 4],
    "max_degree": [20, 1000],
    "fact_weight": [0.25, 0.5, 1.0],
}


USER_BOOST_GRID = [1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0]


def tune_user_boost(questions_path, gold_path, qids: list[str], embedder: Embedder, budgets=BUDGETS, grid=None, log=print) -> dict:
    """Pick the hybrid+userboost factor on dev questions (same objective as `tune`; ties go to the
    smaller boost). Needs no extraction: the control uses no facts."""
    grid = grid or USER_BOOST_GRID
    gold = load_gold(gold_path)
    qs = [q for q in iter_questions(questions_path, set(qids)) if gold[q.qid]["turns"]]
    stores = [(q, build_memory(q.sessions, embedder), gold[q.qid]["turns"]) for q in qs]
    results = []
    for boost in grid:
        scores = []
        for q, store, g in stores:
            r = Retriever(store, embedder.embed, user_boost=boost)
            hits = [all_gold_recall(r.retrieve("hybrid+userboost", q.question, b, q.question_date).turn_ids, g) for b in budgets]
            scores.append(sum(hits) / len(budgets))
        results.append({"user_boost": boost, "objective": sum(scores) / len(scores)})
        if log:
            log(f"user_boost {boost} -> {results[-1]['objective']:.4f}")
    best = max(results, key=lambda r: r["objective"])  # max keeps the first (smallest) of ties
    return {"n_questions": len(stores), "budgets": list(budgets), "user_boost": best["user_boost"], "best": best, "all": results}


def tune(questions_path, gold_path, qids: list[str], embedder: Embedder, extractor: Extractor, budgets=BUDGETS, grid=None, log=print) -> dict:
    """Grid search over graph-arm caps on dev questions; objective: all-gold recall averaged over budgets."""
    import itertools

    grid = grid or TUNING_GRID
    gold = load_gold(gold_path)
    stores = []
    for q in iter_questions(questions_path, set(qids)):
        if gold[q.qid]["turns"]:
            stores.append((q, build_memory(q.sessions, embedder, extractor), gold[q.qid]["turns"]))
    keys = list(grid)
    results = []
    for combo in itertools.product(*(grid[k] for k in keys)):
        p = GraphParams(**dict(zip(keys, combo)))
        scores = []
        for q, store, g in stores:
            r = Retriever(store, embedder.embed, p)
            scores.append(sum(all_gold_recall(r.retrieve("graph", q.question, b, q.question_date).turn_ids, g) for b in budgets) / len(budgets))
        results.append({"params": p.as_dict(), "objective": sum(scores) / len(scores)})
        if log:
            log(f"tune {len(results)} {dict(zip(keys, combo))} -> {results[-1]['objective']:.4f}")
    results.sort(key=lambda r: -r["objective"])
    hybrid = []
    for q, store, g in stores:
        r = Retriever(store, embedder.embed)
        hybrid.append(sum(all_gold_recall(r.retrieve("hybrid", q.question, b, q.question_date).turn_ids, g) for b in budgets) / len(budgets))
    return {"n_questions": len(stores), "budgets": list(budgets), "hybrid_objective": sum(hybrid) / len(hybrid), "best": results[0], "all": results}
