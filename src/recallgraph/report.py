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


def category_table(path: str | Path, budget: str, arms=("dense", "hybrid", "hybrid+userboost", "graph")) -> str:
    r = json.loads(Path(path).read_text())
    cats = r["summary"]["by_budget"][budget]["by_category"]
    arms = [a for a in arms if a in next(iter(cats.values()))]
    diffs = [k for k in ("graph - hybrid", "graph - hybrid+userboost") if k in next(iter(cats.values()))]
    out = [f"Per category at {budget} tokens (all-gold recall; graph minus a baseline, paired).\n"]
    out.append("| Category | n | " + " | ".join(arms + diffs) + " |")
    out.append("|---|---|" + "---|" * (len(arms) + len(diffs)))
    for c, v in cats.items():
        out.append(f"| {c} | {v['n']} | " + " | ".join([pct(v[a]) for a in arms] + [pp(v[k]) for k in diffs]) + " |")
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
    keys = [k for k in next(iter(groups.values()))["paired"]]
    out.append("| Questions | n | " + " | ".join(arms + keys) + " |")
    out.append("|---|---|" + "---|" * (len(arms) + len(keys)))
    for name, g in groups.items():
        if not g["n"]:
            continue
        cells = [f"{pct(g['accuracy'][a]['mean'])} [{pct(g['accuracy'][a]['lo'])}, {pct(g['accuracy'][a]['hi'])}]" for a in arms]
        diffs = [f"{pp(g['paired'][k])} ({g['paired'][k]['wins']} won, {g['paired'][k]['losses']} lost)" for k in keys]
        out.append(f"| {name} | {g['n']} | " + " | ".join(cells + diffs) + " |")
    return "\n".join(out)


def calibration_line(path: str | Path) -> str:
    r = json.loads(Path(path).read_text())
    s = r["summary"]
    return (
        f"Judge sanity check (not a reliability estimate): `{r['meta']['judge_model']}` on {s['n']} constructed cases whose labels "
        f"are known by construction (gold restated, another question's answer, \"I don't know\" on abstention questions) "
        f"agreed on {round(s['agreement'] * s['n'])} of {s['n']}. These cases are far easier than real answers; "
        "`results/judge_audit_sheet.csv` holds real answers for grading by hand."
    )
