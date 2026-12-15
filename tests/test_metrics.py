import pytest

from recallgraph.evaluate import summarize_qa, summarize_retrieval
from recallgraph.metrics import all_gold_recall, any_gold_recall, bootstrap_mean, gold_fraction, paired_bootstrap


def test_all_gold_recall_needs_every_evidence_turn():
    assert all_gold_recall(["S01.1", "S02.3"], ["S01.1", "S02.3"]) == 1.0
    assert all_gold_recall(["S01.1"], ["S01.1", "S02.3"]) == 0.0
    assert any_gold_recall(["S01.1"], ["S01.1", "S02.3"]) == 1.0
    assert gold_fraction(["S01.1"], ["S01.1", "S02.3"]) == 0.5
    assert all_gold_recall(["S01.1"], []) is None  # abstention questions have no evidence: not scored


def test_paired_bootstrap_identical_and_shifted():
    same = paired_bootstrap([1, 0, 1, 0], [1, 0, 1, 0])
    assert same["diff"] == same["lo"] == same["hi"] == 0.0 and same["wins"] == same["losses"] == 0
    up = paired_bootstrap([1] * 30, [0] * 30)
    assert up["diff"] == up["lo"] == up["hi"] == 1.0 and up["p_le_0"] == 0.0
    mixed = paired_bootstrap([1, 1, 1, 0] * 10, [0, 1, 1, 1] * 10)
    assert mixed["diff"] == 0.0 and mixed["lo"] < 0 < mixed["hi"]
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 0])


def test_bootstrap_is_seeded():
    x = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    assert bootstrap_mean(x) == bootstrap_mean(x)
    m, lo, hi = bootstrap_mean(x)
    assert m == 0.6 and lo < m < hi


def _row(qid, cat, n_gold, dense, graph):
    arm = lambda v: {"512": {"all": v, "frac": v, "tokens": 500, "chunks": 5, "facts": 0}}
    return {"qid": qid, "category": cat, "n_gold": n_gold, "arms": {"dense": arm(dense), "hybrid": arm(dense), "graph": arm(graph)}}


def test_summarize_retrieval_skips_ungraded_and_pairs():
    rows = [
        _row("a", "knowledge-update", 2, 0.0, 1.0),
        _row("b", "knowledge-update", 1, 1.0, 1.0),
        _row("c", "abstention", 0, None, None),
    ]
    s = summarize_retrieval(rows, budgets=(512,))
    assert s["n_scored"] == 2
    b = s["by_budget"]["512"]
    assert b["recall_all"]["graph"]["mean"] == 1.0 and b["recall_all"]["dense"]["mean"] == 0.5
    assert b["paired"]["graph - dense"]["diff"] == 0.5 and b["paired"]["graph - dense"]["wins"] == 1
    assert b["by_category"]["knowledge-update"]["n"] == 2


def test_summarize_qa_counts_undecided_as_wrong():
    rows = [
        {"category": "knowledge-update", "arms": {"dense": {"correct": True}, "graph": {"correct": None}}},
        {"category": "abstention", "arms": {"dense": {"correct": False}, "graph": {"correct": True}}},
    ]
    s = summarize_qa(rows, baseline_arms=("dense",))
    assert s["undecided_verdicts"] == 1
    g = s["groups"]["knowledge-update + temporal-reasoning"]
    assert g["n"] == 1 and g["accuracy"]["graph"]["mean"] == 0.0 and g["accuracy"]["dense"]["mean"] == 1.0
    assert s["groups"]["abstention"]["accuracy"]["graph"]["mean"] == 1.0


def test_report_renders_the_measured_numbers(tmp_path):
    import json

    from recallgraph import report

    rows = [_row("a", "knowledge-update", 2, 0.0, 1.0), _row("b", "knowledge-update", 1, 1.0, 1.0)]
    p = tmp_path / "r.json"
    p.write_text(json.dumps({"meta": {"slices": ["test:2"]}, "summary": summarize_retrieval(rows, budgets=(512,)), "rows": rows}))
    text = report.retrieval_tables(p)
    assert "| graph | 100.0% [100.0%, 100.0%] |" in text
    assert "| graph - dense | +50.0 pp" in text and "(1 won, 0 lost)" in text
    assert "| knowledge-update | 2 | 50.0% | 50.0% | 100.0% |" in report.category_table(p, "512")
