import pytest

from recallgraph.extract import Extractor
from recallgraph.ingest import build_sessions, count_tokens
from recallgraph.memory import build_memory
from recallgraph.retrieve import ARMS, GraphParams, Retriever, rrf

from .conftest import FakeLLM, extraction_reply


@pytest.fixture
def memory(sessions, embedder):
    return build_memory(sessions, embedder, Extractor(FakeLLM(extraction_reply)))


def test_rrf_orders_by_fused_rank():
    assert rrf([[1, 2, 3], [3, 2, 1]]) == [1, 3, 2]  # 1 and 3 tie (broken by id); 2 is second twice, which scores lower
    assert rrf([[1, 2], [2]]) == [2, 1]
    assert rrf([[1, 2], [2]], weights=[1.0, 0.0]) == [1, 2]


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("budget", [30, 60, 200, 5000])
def test_every_arm_stays_within_budget(memory, embedder, arm, budget):
    r = Retriever(memory, embedder.embed).retrieve(arm, "Where do I live and what is my 10K best?", budget, "2025-06-01T00:00")
    assert r.tokens <= budget
    rendered = [line for line in r.context.splitlines() if line.startswith(("[", "- "))]
    assert sum(count_tokens(line) for line in rendered) == r.tokens  # the count is of what the model sees


def test_packing_skips_what_does_not_fit_and_renders_in_date_order(embedder):
    sessions, _ = build_sessions(
        [
            [{"role": "user", "content": "short note about tea " + "and more words " * 40}],
            [{"role": "user", "content": "tea is nice"}],
            [{"role": "user", "content": "green tea"}],
        ],
        ["2024-03-01", "2024-01-01", "2024-02-01"],
    )
    st = build_memory(sessions, embedder)
    r = Retriever(st, embedder.embed).retrieve("hybrid", "tea", 60)
    # the long turn does not fit in 60 tokens, so it is skipped and both short ones are packed
    assert sorted(r.turn_ids) == ["S01.1", "S02.1"] and r.turn_ids == ["S01.1", "S02.1"]


def test_graph_arm_puts_the_newest_fact_first_and_marks_superseded(memory, embedder):
    r = Retriever(memory, embedder.embed, GraphParams(fact_frac=0.5)).retrieve("graph", "What is my 10K personal best?", 400, "2025-06-01T00:00")
    facts = [memory.fact(f) for f in r.fact_ids]
    pbs = [f.object_name for f in facts if "10k" in f.relation]
    assert pbs[:2] == ["53:12", "58:40"]
    old = next(f.id for f in facts if f.object_name == "58:40")
    assert r.current[old] is False and "superseded" in r.context
    assert "S03.1" in r.turn_ids  # the turn with the newest value is in context


def test_graph_arm_respects_what_was_known_at_query_time(memory, embedder):
    # Asked in December 2024, the move to Pune (learned January 2025) must not appear as current.
    r = Retriever(memory, embedder.embed, GraphParams(fact_frac=0.5)).retrieve("graph", "Where do I live?", 400, "2024-12-01T00:00")
    current = {memory.fact(f).object_name for f, cur in r.current.items() if cur}
    seen = {memory.fact(f).object_name for f in r.fact_ids}
    assert "Bengaluru" in current and "Pune" not in seen
    assert "S03.1" not in r.turn_ids  # nor the turn it was learned in


def test_facts_block_takes_at_most_its_share(memory, embedder):
    p = GraphParams(fact_frac=0.15)
    r = Retriever(memory, embedder.embed, p).retrieve("graph", "Where do I live?", 300, "2025-06-01T00:00")
    fact_tokens = sum(count_tokens(line) for line in r.context.splitlines() if line.startswith("- "))
    assert fact_tokens <= int(300 * 0.15)
    r0 = Retriever(memory, embedder.embed, GraphParams(fact_frac=0.0)).retrieve("graph", "Where do I live?", 300, "2025-06-01T00:00")
    assert r0.fact_ids == [] and "Facts:" not in r0.context


def test_unknown_arm_rejected(memory, embedder):
    with pytest.raises(ValueError):
        Retriever(memory, embedder.embed).retrieve("bm25", "x", 100)


def test_memory_cutoff_is_by_calendar_day(embedder):
    # LongMemEval has evidence timestamped later on the question's own day; it must stay visible.
    sessions, _ = build_sessions(
        [[{"role": "user", "content": "I adopted a cat named Miso"}], [{"role": "user", "content": "I adopted a dog named Rex"}]],
        ["2024-01-01T15:00", "2024-01-02T08:00"],
    )
    st = build_memory(sessions, embedder)
    r = Retriever(st, embedder.embed).retrieve("dense", "What pet did I adopt?", 500, "2024-01-01T09:00")
    assert r.turn_ids == ["S01.1"]
