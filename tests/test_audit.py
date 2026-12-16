import csv
import json

from recallgraph.audit import extraction_usage, family, judge_audit_sheet, sensitivity, sha256_json
from recallgraph.extract import SYSTEM


def _qa_rows(n=20):
    rows = []
    for i in range(n):
        g, h = i % 3 != 0, i % 4 != 0  # some questions where graph and hybrid are judged differently
        rows.append(
            {
                "qid": f"q{i}",
                "category": "temporal-reasoning",
                "question": f"question {i}?",
                "gold": f"gold {i}",
                "arms": {a: {"answer": f"{a} answer {i}", "correct": c} for a, c in (("dense", True), ("hybrid", h), ("graph", g))},
            }
        )
    return rows


def test_audit_sheet_has_every_disagreement_and_blank_human_labels(tmp_path):
    rows = _qa_rows()
    (tmp_path / "qa.json").write_text(json.dumps({"rows": rows}))
    out = judge_audit_sheet(tmp_path / "qa.json", tmp_path / "sheet.csv", total=30)
    sheet = list(csv.DictReader(open(tmp_path / "sheet.csv")))
    disagree = {r["qid"] for r in rows if r["arms"]["graph"]["correct"] != r["arms"]["hybrid"]["correct"]}
    assert out["disagreeing_questions"] == len(disagree) and len(sheet) == out["cases"] == 30
    picked = {(c["qid"], c["arm"]) for c in sheet}
    assert all((q, a) in picked for q in disagree for a in ("graph", "hybrid"))
    assert len(picked) == len(sheet)  # no case twice
    assert all(c["human_label"] == "" and c["judge_verdict"] in ("yes", "no") for c in sheet)
    judge_audit_sheet(tmp_path / "qa.json", tmp_path / "again.csv", total=30)
    assert open(tmp_path / "again.csv").read() == open(tmp_path / "sheet.csv").read()


def test_extraction_usage_counts_only_extraction_requests_of_the_model(tmp_path):
    def put(key, model, system, usage):
        p = tmp_path / key[:2] / f"{key}.json"
        p.parent.mkdir(exist_ok=True)
        p.write_text(json.dumps({"request": {"model": model, "messages": [{"role": "system", "content": system}]}, "response": "", "usage": usage}))

    put("aa1", "m1", SYSTEM, {"prompt_tokens": 100, "completion_tokens": 10})
    put("aa2", "m1", SYSTEM, {"prompt_tokens": 50, "completion_tokens": 5})
    put("bb1", "m1", "You grade answers", {"prompt_tokens": 7, "completion_tokens": 1})
    put("bb2", "m2", SYSTEM, {"prompt_tokens": 9, "completion_tokens": 9})
    assert extraction_usage(tmp_path, "m1") == {
        "model": "m1",
        "requests": 2,
        "prompt_tokens": 150,
        "completion_tokens": 15,
        "total_tokens": 165,
    }


def test_sensitivity_leaves_out_the_excluded_questions(tmp_path):
    def row(qid, g, h):
        return {"qid": qid, "n_gold": 1, "arms": {"graph": {"512": {"all": g}}, "hybrid": {"512": {"all": h}}}}

    rows = [row("a", 1.0, 0.0), row("a_abs", 1.0, 0.0), row("b", 1.0, 1.0), row("c", 0.0, 0.0)]
    (tmp_path / "r.json").write_text(json.dumps({"meta": {"budgets": [512]}, "rows": rows}))
    full = sensitivity(tmp_path / "r.json", None, set(), baselines=("hybrid",))
    cut = sensitivity(tmp_path / "r.json", None, {"a_abs"}, baselines=("hybrid",))
    assert full["retrieval"]["512"]["graph - hybrid"]["diff"] == 0.5
    assert cut["retrieval"]["n_scored"] == 3 and abs(cut["retrieval"]["512"]["graph - hybrid"]["diff"] - 1 / 3) < 1e-9


def test_family_and_hash_helpers():
    assert family("29f2956b_abs") == family("29f2956b") == "29f2956b"
    assert sha256_json({"a": 1, "b": [2]}) == sha256_json({"b": [2], "a": 1})
