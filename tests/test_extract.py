import json

import pytest

from recallgraph.extract import Extractor, add_sessions_facts, batches, entity_key, relation_key, render_session, to_facts
from recallgraph.llm import ReplayMiss
from recallgraph.store import Store

from .conftest import FakeLLM, extraction_reply


def test_entity_key_normalises_people_and_things():
    assert entity_key("I") == entity_key("me") == entity_key("User") == "user"
    assert entity_key("my dog") == entity_key("the dogs") == "dog"
    assert entity_key("Tennis") == "tennis"  # not stemmed to 'tenni'
    assert entity_key("27:12") == "27:12"


def test_relation_key_ignores_word_order_and_filler():
    assert relation_key("personal_best_5k") == relation_key("5k_personal_best") == relation_key("has_current_personal_best_5k")
    assert relation_key("lives_in") != relation_key("works_at")


def test_render_session_sends_user_turns_only(sessions):
    text = render_session(sessions[0])
    assert "[S01.1]" in text and "[S01.2]" not in text
    assert text.startswith("Session S01 (2024-01-14, Sun)")


def test_batches_respect_token_budget(sessions):
    assert [len(b) for b in batches(sessions, max_tokens=10_000)] == [3]
    assert [len(b) for b in batches(sessions, max_tokens=1)] == [1, 1, 1]


def test_to_facts_normalises_and_falls_back(sessions):
    raw = [
        {"turn": "S09.9", "subject": "me", "relation": "Lives_In", "object": "Pune", "exclusive": True},  # unknown turn
        {"turn": "S01.1", "subject": "user", "relation": "likes"},  # no object: dropped
    ]
    facts = to_facts(raw, sessions[0])
    assert len(facts) == 1
    f = facts[0]
    assert (f.subject, f.relation, f.object, f.object_name) == ("user", "in_live", "pune", "Pune")
    assert f.source_turn == "S01.1"  # first user turn of the session
    assert f.valid_from == f.recorded_at == "2024-01-14T07:30"  # session date when none given


def test_extractor_caches_per_session(tmp_path, sessions):
    llm = FakeLLM(extraction_reply)
    ex = Extractor(llm, tmp_path)
    raw = ex.extract(sessions)
    assert len(llm.calls) == 1 and len(raw["S01"]) == 2 and len(raw["S03"]) == 2
    # A second extractor over the same cache, with one session shared, makes no new call for it.
    llm2 = FakeLLM(extraction_reply)
    raw2 = Extractor(llm2, tmp_path).extract(sessions[:2])
    assert llm2.calls == [] and raw2["S02"] == raw["S02"]


def test_bad_reply_is_recorded_not_fatal(tmp_path, sessions):
    ex = Extractor(FakeLLM(lambda m: "not json at all"), tmp_path)
    raw = ex.extract(sessions)
    assert raw == {"S01": [], "S02": [], "S03": []}
    assert ex.failures and "S01" in ex.failures[0]
    assert not list(tmp_path.iterdir())  # failures are not cached, so a rerun retries them


def test_replay_miss_propagates(sessions):
    def miss(messages):
        raise ReplayMiss("x")

    with pytest.raises(ReplayMiss):
        Extractor(FakeLLM(miss)).extract(sessions)


def test_facts_from_extraction_link_supersession(sessions):
    st = Store()
    raw = {k: json.loads(extraction_reply([{"content": f"Session {k} "}]))["facts"] for k in ("S01", "S02", "S03")}
    assert add_sessions_facts(st, sessions, raw) == 6
    # lives_in and the 10K best (written two ways by the model) both chain old -> new
    assert st.stats()["supersedes"] == 2
    current = {st.fact(i).object_name for i in st.facts_as_of("2025-06-01")}
    assert {"Pune", "53:12", "Mango", "beagle"} == current


def test_unpadded_turn_labels_are_accepted(sessions):
    reply = json.dumps({"facts": [{"turn": "S3.1", "subject": "user", "relation": "lives_in", "object": "Pune", "exclusive": True}]})
    raw = Extractor(FakeLLM(lambda m: reply)).extract(sessions)
    assert raw["S03"] == [{"turn": "S03.1", "subject": "user", "relation": "lives_in", "object": "Pune", "exclusive": True}]
