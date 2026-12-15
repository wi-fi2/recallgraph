"""LongMemEval (cleaned, S variant) -> per-question histories, with gold evidence kept apart.

`prepare` reads the dataset once and writes two files:

- questions.jsonl: what a memory system may see (question, date, the haystack sessions with
  neutral labels). The `has_answer` flags and the dataset session ids are dropped here.
- gold.json: the evidence turn and session labels per question. Only the scorer reads it.

The dev/test split is by question and fixed by a seeded hash, so it does not depend on file order.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .ingest import Session, build_sessions

CATEGORIES = [
    "single-session-user",
    "single-session-assistant",
    "single-session-preference",
    "multi-session",
    "knowledge-update",
    "temporal-reasoning",
]


@dataclass
class Question:
    qid: str
    qtype: str
    question: str
    question_date: str
    answer: str
    sessions: list[Session]

    @property
    def abstention(self) -> bool:
        return self.qid.endswith("_abs")

    @property
    def category(self) -> str:
        return "abstention" if self.abstention else self.qtype


def _hash01(text: str) -> float:
    return int(hashlib.sha256(text.encode()).hexdigest()[:12], 16) / 16**12


def split_of(qid: str, seed: int = 0, dev_frac: float = 0.2) -> str:
    return "dev" if _hash01(f"split:{seed}:{qid}") < dev_frac else "test"


def seeded_order(qids: list[str], seed: int = 0) -> list[str]:
    """A seeded shuffle that does not depend on input order: sort by a keyed hash."""
    return sorted(qids, key=lambda q: _hash01(f"order:{seed}:{q}"))


def prepare(raw_path: str | Path, out_dir: str | Path) -> dict:
    from .ingest import parse_date

    raw = json.loads(Path(raw_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gold, n = {}, 0
    with open(out / "questions.jsonl", "w") as f:
        for q in raw:
            sessions, order = build_sessions(q["haystack_sessions"], q["haystack_dates"])
            evidence_ids = set(q.get("answer_session_ids") or [])
            gold_turns, gold_sessions = [], []
            for s, i in zip(sessions, order):
                if q["haystack_session_ids"][i] in evidence_ids:
                    gold_sessions.append(s.label)
                for t, rt in zip(s.turns, q["haystack_sessions"][i]):
                    if rt.get("has_answer"):
                        gold_turns.append(t.turn_id)
            gold[q["question_id"]] = {"turns": gold_turns, "sessions": gold_sessions}
            rec = {
                "qid": q["question_id"],
                "qtype": q["question_type"],
                "question": q["question"],
                "question_date": parse_date(q["question_date"]),
                "answer": str(q["answer"]),
                "sessions": [{"label": s.label, "date": s.date, "turns": [[t.role, t.content] for t in s.turns]} for s in sessions],
            }
            f.write(json.dumps(rec) + "\n")
            n += 1
    (out / "gold.json").write_text(json.dumps(gold))
    return {"questions": n, "with_turn_gold": sum(1 for g in gold.values() if g["turns"])}


def _question_from(rec: dict) -> Question:
    from .ingest import Turn

    sessions = []
    for s in rec["sessions"]:
        sess = Session(s["label"], s["date"])
        sess.turns = [Turn(s["label"], j + 1, role, content, s["date"]) for j, (role, content) in enumerate(s["turns"])]
        sessions.append(sess)
    return Question(rec["qid"], rec["qtype"], rec["question"], rec["question_date"], rec["answer"], sessions)


def iter_questions(path: str | Path, qids: set[str] | None = None) -> Iterator[Question]:
    with open(path) as f:
        for line in f:
            if qids is not None:
                head = line[:80]
                qid = head.split('"qid": "', 1)[1].split('"', 1)[0]
                if qid not in qids:
                    continue
            yield _question_from(json.loads(line))


def question_index(path: str | Path) -> list[dict]:
    """qid, type and split of every question, without loading the haystacks."""
    out = []
    with open(path) as f:
        for line in f:
            rec = json.loads(line)
            out.append({"qid": rec["qid"], "qtype": rec["qtype"], "abstention": rec["qid"].endswith("_abs")})
    return out


def load_gold(path: str | Path) -> dict[str, dict]:
    return json.loads(Path(path).read_text())
