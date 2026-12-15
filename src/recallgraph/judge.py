"""LLM judge for QA answers, and its agreement with labels known by construction.

The criteria follow LongMemEval's judge (written here in our own words): an answer is correct if it
contains the gold answer or an equivalent; for temporal questions an off-by-one count of days is
accepted; for knowledge updates an answer that mentions the old value is correct if it gives the
updated one as the answer; for abstention questions an answer is correct if it says the
information is not available.
"""

from __future__ import annotations

import re

from .llm import LLM

BASE = """You grade a chat assistant's answer to a question about the user's own past.
Reply with one word: yes if the answer is correct, no if it is not.

The answer is correct if it contains the gold answer or something equivalent to it, or if it
contains all the steps that lead to the gold answer. It is not correct if it gives only part of
the required information, gives a different answer, or says it does not know."""

EXTRA = {
    "temporal-reasoning": "Do not penalise an off-by-one error in a count of days, weeks or months "
    "(for example 18 days where the gold answer is 19).",
    "knowledge-update": "If the answer mentions earlier information as well as the updated value, it is "
    "correct as long as the value it gives as the current answer matches the gold answer.",
    "single-session-preference": "The gold answer is a rubric describing a good personalised reply. The "
    "answer is correct if it recalls and uses the user's personal information as the rubric describes; it "
    "need not mention every point.",
}

ABSTENTION = """You grade a chat assistant's answer to a question about the user's own past. The
question cannot be answered from the user's history: it asks about something that was never
mentioned. Reply with one word: yes if the assistant says it does not know or that the information
is not available, no if it gives an answer as though it knew."""


def judge_messages(category: str, question: str, gold: str, answer: str) -> list[dict]:
    if category == "abstention":
        system = ABSTENTION
        user = f"Question: {question}\nExplanation of why it cannot be answered: {gold}\nAssistant's answer: {answer}\n\nyes or no?"
    else:
        system = BASE + ("\n\n" + EXTRA[category] if category in EXTRA else "")
        user = f"Question: {question}\nGold answer: {gold}\nAssistant's answer: {answer}\n\nyes or no?"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> bool | None:
    m = re.search(r"\b(yes|no)\b", text.strip().lower())
    return None if not m else m.group(1) == "yes"


def judge(llm: LLM, category: str, question: str, gold: str, answer: str) -> bool | None:
    return parse_verdict(llm.complete(judge_messages(category, question, gold, answer), max_tokens=10))


def calibration_cases(questions: list[dict], n_pairs: int = 20, n_abstention: int = 5) -> list[dict]:
    """Cases whose correct label a person can check at a glance.

    For answerable questions: the gold answer itself in a sentence (label yes) and the gold answer of
    another question of the same category (label no). For abstention questions: "I don't know"
    (yes) and a confident made-up answer taken from another question (no).
    questions: dicts with qid, category, question, answer, in a fixed (seeded) order.
    """
    cases = []
    answerable = [q for q in questions if q["category"] != "abstention"]
    for i, q in enumerate(answerable[:n_pairs]):
        same = [o for o in answerable if o["category"] == q["category"] and o["qid"] != q["qid"] and o["answer"] != q["answer"]]
        other = same[i % len(same)] if same else answerable[(i + 1) % len(answerable)]
        cases.append({**q, "candidate": f"Based on what you told me: {q['answer']}", "label": True, "kind": "gold restated"})
        cases.append({**q, "candidate": f"Based on what you told me: {other['answer']}", "label": False, "kind": "other question's answer"})
    abst = [q for q in questions if q["category"] == "abstention"]
    for i, q in enumerate(abst[:n_abstention]):
        donor = answerable[i % len(answerable)]
        cases.append({**q, "candidate": "I don't know.", "label": True, "kind": "abstains"})
        cases.append({**q, "candidate": f"Based on what you told me: {donor['answer']}", "label": False, "kind": "made-up answer"})
    return cases


def agreement(labels: list[bool], verdicts: list[bool | None]) -> dict:
    pairs = [(a, b) for a, b in zip(labels, verdicts)]
    decided = [(a, b) for a, b in pairs if b is not None]
    agree = sum(a == b for a, b in decided)
    tp = sum(a and b for a, b in decided)
    tn = sum((not a) and (not b) for a, b in decided)
    pos = sum(a for a, _ in decided)
    neg = len(decided) - pos
    po = agree / len(decided) if decided else float("nan")
    pyes = (sum(b for _, b in decided) / len(decided)) if decided else 0
    pe = (pos / len(decided)) * pyes + (neg / len(decided)) * (1 - pyes) if decided else 0
    kappa = (po - pe) / (1 - pe) if decided and pe < 1 else float("nan")
    return {
        "n": len(pairs),
        "undecided": len(pairs) - len(decided),
        "agreement": po,
        "kappa": kappa,
        "true_positive_rate": tp / pos if pos else float("nan"),
        "true_negative_rate": tn / neg if neg else float("nan"),
    }
