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


def facts_block_line(path: str | Path, arm: str = "graph") -> str:
    r = json.loads(Path(path).read_text())
    rows, budgets = r["rows"], [str(b) for b in r["meta"]["budgets"]]
    nonempty = {b: sum(x["arms"][arm][b]["facts"] > 0 for x in rows) for b in budgets}
    mean = {b: sum(x["arms"][arm][b]["facts"] for x in rows) / len(rows) for b in budgets}
    return (
        f"Facts block ({arm}, all {len(rows)} questions): non-empty for "
        + ", ".join(f"{nonempty[b]} at {b}" for b in budgets)
        + " tokens; mean fact lines "
        + ", ".join(f"{mean[b]:.1f}" for b in budgets)
        + "."
    )


def expansion_line(path: str | Path, base: str = "hybrid") -> str:
    """How much of graph's paired gain over `base` is lost without the one-hop expansion."""
    s = json.loads(Path(path).read_text())["summary"]["by_budget"]
    parts = []
    for b, sb in s.items():
        full, noexp = sb["paired"][f"graph - {base}"], sb["paired"][f"graph:no-expansion - {base}"]
        net, net0 = full["wins"] - full["losses"], noexp["wins"] - noexp["losses"]
        share = f"{100 * (net - net0) / net:.0f}%" if net else "n/a"
        parts.append(
            f"{b} tokens: {100 * full['diff']:+.1f} -> {100 * noexp['diff']:+.1f} pp, net wins {net} -> {net0} ({net - net0} of {net} lost, {share})"
        )
    return f"Removing the expansion (graph minus {base}): " + "; ".join(parts) + "."


def qa_join_line(retrieval_path: str | Path, qa_path: str | Path) -> str:
    """Join QA verdicts with all-gold recall at the QA budget (the QA contexts are the same retrievals)."""
    qa = json.loads(Path(qa_path).read_text())
    rt = {x["qid"]: x for x in json.loads(Path(retrieval_path).read_text())["rows"]}
    b = str(qa["meta"]["budget"])
    rows = [x for x in qa["rows"] if x["category"] in ("knowledge-update", "temporal-reasoning") and x["qid"] in rt]
    parts = []
    for a in qa["rows"][0]["arms"]:
        have = [x for x in rows if rt[x["qid"]]["arms"][a][b]["all"] == 1.0]
        wrong = sum(not x["arms"][a]["correct"] for x in have)
        lucky = sum(bool(x["arms"][a]["correct"]) for x in rows if x not in have)
        parts.append(f"{a}: all gold in context for {len(have)} of {len(rows)}, of which {wrong} judged wrong; {lucky} judged right without it")
    return f"QA joined with recall at {b} tokens: " + "; ".join(parts) + "."
