"""Facts about the data, the split and the runs that the README quotes, computed rather than copied.

`recallgraph audit` writes them to results/audit.json:

- extraction usage, summed from the cached responses of the extraction requests;
- how many questions have evidence later on the question's own calendar day;
- what share of gold evidence turns are user turns (the extractor reads only user turns);
- answerable / `_abs` question families that cross the dev/test split, and a sensitivity analysis
  of the headline differences without them;
- patterns in the built stores that the temporal and retrieval fixes touch;
- hashes of the split and of the tuning configuration.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .data import iter_questions, load_gold, question_index, split_of
from .metrics import paired_bootstrap


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def split_hash(questions_path, seed: int = 0) -> str:
    """Hash of the dev and test question lists: any change to the split changes it."""
    idx = question_index(questions_path)
    split = {s: sorted(r["qid"] for r in idx if split_of(r["qid"], seed) == s) for s in ("dev", "test")}
    return sha256_json(split)


def extraction_usage(cache_dir, model: str) -> dict:
    """Requests, prompt and completion tokens of every cached extraction request for `model`."""
    from .extract import SYSTEM

    n = prompt = completion = 0
    for p in sorted(Path(cache_dir).glob("*/*.json")):
        rec = json.loads(p.read_text())
        req = rec["request"]
        if req.get("model") == model and req["messages"][0]["content"] == SYSTEM:
            n += 1
            prompt += rec.get("usage", {}).get("prompt_tokens", 0) or 0
            completion += rec.get("usage", {}).get("completion_tokens", 0) or 0
    return {"model": model, "requests": n, "prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}


def same_day_evidence(questions_path, gold_path) -> dict:
    """Questions whose gold evidence sessions include one dated after the question's time but on its
    calendar day (the reason the memory cut-off is by day)."""
    gold = load_gold(gold_path)
    by_type: dict[str, int] = {}
    for q in iter_questions(questions_path):
        dates = {s.label: s.date for s in q.sessions}
        later = [dates[s] for s in gold[q.qid]["sessions"] if dates[s] > q.question_date and dates[s][:10] == q.question_date[:10]]
        if later:
            by_type[q.qtype] = by_type.get(q.qtype, 0) + 1
    return {"questions": sum(by_type.values()), "by_type": dict(sorted(by_type.items()))}


def gold_roles(questions_path, gold_path, qids: list[str]) -> dict:
    gold = load_gold(gold_path)
    user = total = 0
    for q in iter_questions(questions_path, set(qids)):
        roles = {t.turn_id: t.role for s in q.sessions for t in s.turns}
        for t in gold[q.qid]["turns"]:
            total += 1
            user += roles[t] == "user"
    return {"gold_turns": total, "user_turns": user, "user_share": user / total if total else None}


def family(qid: str) -> str:
    return qid.removesuffix("_abs")


def crossing_families(questions_path, seed: int = 0) -> list[str]:
    """Families (a question and its `_abs` variant) whose members fall on both sides of the split."""
    fams: dict[str, set[str]] = {}
    for r in question_index(questions_path):
        fams.setdefault(family(r["qid"]), set()).add(split_of(r["qid"], seed))
    return sorted(f for f, sides in fams.items() if len(sides) > 1)


def sensitivity(retrieval_path, qa_path, exclude: set[str], baselines=("hybrid", "hybrid+userboost", "dense")) -> dict:
    """Graph minus each baseline with the questions in `exclude` left out of test."""
    out: dict = {"excluded": sorted(exclude), "retrieval": {}, "qa": {}}
    r = json.loads(Path(retrieval_path).read_text())
    rows = [x for x in r["rows"] if x["n_gold"] > 0 and x["qid"] not in exclude]
    out["retrieval"]["n_scored"] = len(rows)
    for b in map(str, r["meta"]["budgets"]):
        out["retrieval"][b] = {
            f"graph - {base}": paired_bootstrap([x["arms"]["graph"][b]["all"] for x in rows], [x["arms"][base][b]["all"] for x in rows])
            for base in baselines
            if base in rows[0]["arms"]
        }
    if qa_path and Path(qa_path).exists():
        q = json.loads(Path(qa_path).read_text())
        rows = [x for x in q["rows"] if x["category"] in ("knowledge-update", "temporal-reasoning") and x["qid"] not in exclude]
        val = lambda x, a: 1.0 if x["arms"][a]["correct"] else 0.0  # noqa: E731
        out["qa"]["n"] = len(rows)
        out["qa"].update(
            {
                f"graph - {base}": paired_bootstrap([val(x, "graph") for x in rows], [val(x, base) for x in rows])
                for base in baselines
                if base in rows[0]["arms"]
            }
        )
    return out


def store_patterns(questions_path, qids: list[str], embedder, extractor) -> dict:
    """Counts in the built stores that the correctness fixes could change."""
    from .memory import build_memory
    from .retrieve import day_end

    c = {
        "questions": 0,
        "facts": 0,
        "exclusive_facts": 0,
        "supersedes_edges": 0,
        "restated_value_groups": 0,
        "questions_with_known_successor_not_yet_valid": 0,
        "facts_from_multi_chunk_turns": 0,
        "sessions_after_question_day": 0,
    }
    multi_chunk = "select count(*) from facts f where (select count(*) from chunks c where c.turn_id = f.source_turn) > 1"
    restated = "select count(*) from (select 1 from facts where exclusive = 1 group by subject, relation, object having count(*) > 1)"
    not_yet_valid = "select count(*) from supersedes where recorded_at <= ? and at > ?"
    for q in iter_questions(questions_path, set(qids)):
        db = build_memory(q.sessions, embedder, extractor).db
        as_of = day_end(q.question_date)
        c["questions"] += 1
        c["facts"] += db.execute("select count(*) from facts").fetchone()[0]
        c["exclusive_facts"] += db.execute("select count(*) from facts where exclusive = 1").fetchone()[0]
        c["supersedes_edges"] += db.execute("select count(*) from supersedes").fetchone()[0]
        c["restated_value_groups"] += db.execute(restated).fetchone()[0]
        c["questions_with_known_successor_not_yet_valid"] += db.execute(not_yet_valid, (as_of, as_of)).fetchone()[0] > 0
        c["facts_from_multi_chunk_turns"] += db.execute(multi_chunk).fetchone()[0]
        c["sessions_after_question_day"] += sum(s.date > as_of for s in q.sessions)
    return c
