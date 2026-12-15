import json

import pytest

from recallgraph.judge import agreement, calibration_cases, judge_messages, parse_verdict
from recallgraph.llm import LLM, ReplayMiss, clean_text, load_env_file, parse_json, request_key


def _live(tmp_path, monkeypatch, reply="Pune [S03.1]"):
    llm = LLM("some-model", "gemini", cache_dir=tmp_path)
    calls = []

    def fake_post(body):
        calls.append(body)
        return reply, {"prompt_tokens": 10, "completion_tokens": 2}

    monkeypatch.setattr(llm, "_post", fake_post)
    return llm, calls


def test_cache_makes_reruns_free(tmp_path, monkeypatch):
    llm, calls = _live(tmp_path, monkeypatch)
    msgs = [{"role": "user", "content": "Where do I live?"}]
    assert llm.complete(msgs) == llm.complete(msgs) == "Pune [S03.1]"
    assert len(calls) == 1 and llm.usage.calls == 1 and llm.usage.cached == 1


def test_replay_is_deterministic_and_offline(tmp_path, monkeypatch):
    llm, _ = _live(tmp_path, monkeypatch)
    msgs = [{"role": "user", "content": "Where do I live?"}]
    first = llm.complete(msgs, max_tokens=50)
    replay = LLM("some-model", "gemini", mode="replay", extra_dirs=[tmp_path])
    monkeypatch.setattr(replay, "_post", lambda body: pytest.fail("replay mode must not call the network"))
    assert [replay.complete(msgs, max_tokens=50) for _ in range(3)] == [first] * 3
    with pytest.raises(ReplayMiss):
        replay.complete(msgs, max_tokens=51)  # any parameter change is a different request
    with pytest.raises(ReplayMiss):
        LLM("other-model", mode="replay", extra_dirs=[tmp_path]).complete(msgs, max_tokens=50)


def test_cache_never_holds_the_api_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test-SENTINEL-123")
    llm, _ = _live(tmp_path, monkeypatch)
    llm.complete([{"role": "user", "content": "hi"}])
    for p in tmp_path.rglob("*.json"):
        assert "SENTINEL" not in p.read_text()


def test_request_key_is_order_insensitive_for_dict_keys():
    assert request_key({"a": 1, "b": [1, 2]}) == request_key({"b": [1, 2], "a": 1})
    assert request_key({"a": 1}) != request_key({"a": 2})


def test_env_file_loads_without_overriding(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text("# comment\nRG_TEST_A=1\nRG_TEST_B='two'\nRG_TEST_EMPTY=\n")
    monkeypatch.setenv("RG_TEST_A", "already")
    monkeypatch.delenv("RG_TEST_B", raising=False)
    assert load_env_file(f) == ["RG_TEST_B"]
    import os

    assert os.environ["RG_TEST_A"] == "already" and os.environ["RG_TEST_B"] == "two"
    monkeypatch.delenv("RG_TEST_B")


def test_clean_text_and_parse_json():
    assert clean_text("<thought>hmm</thought>OK") == "OK"
    assert clean_text("<think>x</think> yes") == "yes"
    assert parse_json('```json\n{"facts": []}\n```') == {"facts": []}
    assert parse_json('Here you go: {"a": [1, 2]} hope that helps') == {"a": [1, 2]}
    with pytest.raises(ValueError):
        parse_json("no json")


def test_parse_verdict():
    assert parse_verdict("Yes.") is True and parse_verdict("no") is False
    assert parse_verdict("The answer is correct: yes") is True
    assert parse_verdict("unclear") is None


def test_judge_prompt_varies_by_category():
    ku = judge_messages("knowledge-update", "q", "gold", "ans")[0]["content"]
    tr = judge_messages("temporal-reasoning", "q", "gold", "ans")[0]["content"]
    ab = judge_messages("abstention", "q", "why", "ans")[0]["content"]
    assert "updated value" in ku and "off-by-one" in tr and "cannot be answered" in ab


def test_calibration_cases_have_known_labels():
    qs = [{"qid": f"q{i}", "category": "knowledge-update", "question": f"Q{i}?", "answer": f"A{i}"} for i in range(4)]
    qs.append({"qid": "x_abs", "category": "abstention", "question": "Sister?", "answer": "never mentioned"})
    cases = calibration_cases(qs, n_pairs=3, n_abstention=1)
    assert len(cases) == 8 and sum(c["label"] for c in cases) == 4
    for c in cases:
        if c["kind"] == "gold restated":
            assert c["answer"] in c["candidate"]
        if c["kind"] == "other question's answer":
            assert c["answer"] not in c["candidate"]


def test_agreement_and_kappa():
    a = agreement([True, True, False, False], [True, True, False, False])
    assert a["agreement"] == 1.0 and a["kappa"] == 1.0
    b = agreement([True, False, True, False], [True, True, None, False])
    assert b["undecided"] == 1 and b["agreement"] == pytest.approx(2 / 3)
    assert b["true_positive_rate"] == 1.0 and b["true_negative_rate"] == 0.5
    json.dumps(b)
