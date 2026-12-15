import json

from recallgraph.data import iter_questions, load_gold, prepare, seeded_order, split_of
from recallgraph.ingest import build_sessions, chunk_sessions, count_tokens, parse_date


def test_parse_date_formats():
    assert parse_date("2023/05/20 (Sat) 02:21") == "2023-05-20T02:21"
    assert parse_date("2024-01-14T07:30") == "2024-01-14T07:30"
    assert parse_date("2024-01-14") == "2024-01-14T00:00"


def test_sessions_sorted_by_date_with_neutral_labels():
    raw = [[{"role": "user", "content": "b"}], [{"role": "user", "content": "a"}]]
    sessions, order = build_sessions(raw, ["2023/05/21 (Sun) 10:00", "2023/05/20 (Sat) 09:00"])
    assert [s.label for s in sessions] == ["S01", "S02"] and order == [1, 0]
    assert sessions[0].turns[0].content == "a" and sessions[0].turns[0].turn_id == "S01.1"


def test_long_turns_split_under_the_cap():
    text = "This is a sentence about running. " * 80
    sessions, _ = build_sessions([[{"role": "assistant", "content": text}]], ["2024-01-01"])
    chunks = chunk_sessions(sessions, max_tokens=50)
    assert len(chunks) > 1 and all(count_tokens(c.text) <= 50 for c in chunks)
    assert chunks[0].chunk_id == "S01.1/1" and {c.turn_id for c in chunks} == {"S01.1"}
    assert " ".join(c.text for c in chunks).split() == text.split()  # nothing lost


def test_split_is_stable_and_order_free():
    qids = [f"q{i}" for i in range(400)]
    assert [split_of(q) for q in qids] == [split_of(q) for q in reversed(qids)][::-1]
    dev = sum(split_of(q) == "dev" for q in qids)
    assert 50 < dev < 110  # about 20%
    assert seeded_order(qids) == seeded_order(list(reversed(qids)))
    assert seeded_order(qids, seed=1) != seeded_order(qids, seed=0)


def test_prepare_keeps_gold_out_of_the_memory_input(tmp_path):
    raw = [
        {
            "question_id": "q1_abs",
            "question_type": "knowledge-update",
            "question": "Where do I live?",
            "question_date": "2023/06/01 (Thu) 10:00",
            "answer": "Pune",
            "answer_session_ids": ["answer_abc_1"],
            "haystack_dates": ["2023/05/02 (Tue) 10:00", "2023/05/01 (Mon) 10:00"],
            "haystack_session_ids": ["answer_abc_1", "sharegpt_xyz"],
            "haystack_sessions": [
                [{"role": "user", "content": "I moved to Pune.", "has_answer": True}, {"role": "assistant", "content": "Nice!"}],
                [{"role": "user", "content": "Write a poem."}],
            ],
        }
    ]
    src = tmp_path / "raw.json"
    src.write_text(json.dumps(raw))
    assert prepare(src, tmp_path / "out") == {"questions": 1, "with_turn_gold": 1}
    text = (tmp_path / "out" / "questions.jsonl").read_text()
    assert "has_answer" not in text and "answer_abc" not in text and "sharegpt" not in text
    assert load_gold(tmp_path / "out" / "gold.json") == {"q1_abs": {"turns": ["S02.1"], "sessions": ["S02"]}}
    q = next(iter_questions(tmp_path / "out" / "questions.jsonl"))
    assert q.abstention and q.category == "abstention" and q.sessions[1].turns[0].content == "I moved to Pune."
    assert list(iter_questions(tmp_path / "out" / "questions.jsonl", {"other"})) == []
