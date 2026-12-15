"""Markdown tables straight from the results JSON, so the README never carries hand-copied numbers."""

from __future__ import annotations

import json
from pathlib import Path


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def pp(d: dict) -> str:
    return f"{100 * d['diff']:+.1f} pp [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"


def retrieval_tables(path: str | Path) -> str:
    r = json.loads(Path(path).read_text())
    s, meta = r["summary"], r["meta"]
    budgets = list(s["by_budget"])
    arms = list(s["by_budget"][budgets[0]]["recall_all"])
    out = [f"All-gold-evidence recall, {s['n_scored']} scored questions ({meta['slices']}); 95% bootstrap intervals.\n"]
    out.append("| Arm | " + " | ".join(f"{b} tokens" for b in budgets) + " |")
    out.append("|---|" + "---|" * len(budgets))
    for a in arms:
        cells = []
        for b in budgets:
            v = s["by_budget"][b]["recall_all"][a]
            cells.append(f"{pct(v['mean'])} [{pct(v['lo'])}, {pct(v['hi'])}]")
        out.append(f"| {a} | " + " | ".join(cells) + " |")
    out.append("")
    out.append("| Paired difference | " + " | ".join(f"{b} tokens" for b in budgets) + " |")
    out.append("|---|" + "---|" * len(budgets))
    for k in s["by_budget"][budgets[0]]["paired"]:
        cells = []
        for b in budgets:
            d = s["by_budget"][b]["paired"][k]
            cells.append(f"{pp(d)} ({d['wins']} won, {d['losses']} lost)")
        out.append(f"| {k} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def category_table(path: str | Path, budget: str, arms=("dense", "hybrid", "graph")) -> str:
    r = json.loads(Path(path).read_text())
    cats = r["summary"]["by_budget"][budget]["by_category"]
    out = [f"Per category at {budget} tokens (all-gold recall; graph minus hybrid, paired).\n"]
    out.append("| Category | n | " + " | ".join(arms) + " | graph - hybrid |")
    out.append("|---|---|" + "---|" * (len(arms) + 1))
    for c, v in cats.items():
        out.append(f"| {c} | {v['n']} | " + " | ".join(pct(v[a]) for a in arms) + f" | {pp(v['graph - hybrid'])} |")
    return "\n".join(out)


def qa_table(path: str | Path) -> str:
    r = json.loads(Path(path).read_text())
    s, meta = r["summary"], r["meta"]
    groups = s["groups"]
    arms = list(next(iter(groups.values()))["accuracy"])
    out = [
        f"QA accuracy at {meta['budget']} tokens; answers by `{meta['answer_model']}`, judged by `{meta['judge_model']}`; "
        f"{s['n_questions']} questions, {s['undecided_verdicts']} undecided verdicts (counted wrong).\n"
    ]
    out.append("| Questions | n | " + " | ".join(arms) + " | graph - dense | graph - hybrid |")
    out.append("|---|---|" + "---|" * (len(arms) + 2))
    for name, g in groups.items():
        if not g["n"]:
            continue
        cells = [f"{pct(g['accuracy'][a]['mean'])} [{pct(g['accuracy'][a]['lo'])}, {pct(g['accuracy'][a]['hi'])}]" for a in arms]
        diffs = [pp(g["paired"][k]) for k in ("graph - dense", "graph - hybrid") if k in g["paired"]]
        out.append(f"| {name} | {g['n']} | " + " | ".join(cells + diffs) + " |")
    return "\n".join(out)


def calibration_line(path: str | Path) -> str:
    r = json.loads(Path(path).read_text())
    s = r["summary"]
    return (
        f"Judge `{r['meta']['judge_model']}` on {s['n']} cases with labels known by construction: agreement {pct(s['agreement'])}, "
        f"Cohen's kappa {s['kappa']:.2f}, true-positive rate {pct(s['true_positive_rate'])}, true-negative rate "
        f"{pct(s['true_negative_rate'])}, {s['undecided']} undecided."
    )
