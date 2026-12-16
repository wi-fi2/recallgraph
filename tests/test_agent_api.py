import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from recallgraph import demo
from recallgraph.agent import ABSTAIN, build_agent, is_abstention, parse_citations, sqlite_checkpointer
from recallgraph.extract import Extractor
from recallgraph.llm import LLM
from recallgraph.memory import build_memory
from recallgraph.retrieve import Retriever
from recallgraph.server import create_app
from recallgraph.store import Store

from .conftest import DATES, RAW_SESSIONS, FakeLLM, extraction_reply

REPO_DEMO = Path(__file__).resolve().parents[1] / "demo"


def answer_reply(messages):
    ctx = messages[-1]["content"]
    if "Pune" in ctx and "live" in ctx:
        return "You live in Pune [S03.1]. Before that, Bengaluru [S01.1] and [S99.9]."
    return "I don't know."


def test_citations_and_abstention_parsing():
    assert parse_citations("Pune [S03.1], before that [S01.1; S02.1/2] and [S03.1]") == ["S03.1", "S01.1", "S02.1"]
    assert is_abstention("I don't know.") and is_abstention("I do not know that") and not is_abstention("Pune")


def test_agent_answers_with_validated_citations(sessions, embedder):
    store = build_memory(sessions, embedder, Extractor(FakeLLM(extraction_reply)))
    llm = FakeLLM(answer_reply)
    agent = build_agent(Retriever(store, embedder.embed), llm)
    s = agent.invoke({"question": "Where do I live?", "today": "2025-06-01T00:00", "arm": "graph", "budget": 400})
    assert s["answer"].startswith("You live in Pune") and not s["abstained"]
    assert "S03.1" in s["citations"] and s["invalid_citations"] == ["S99.9"]  # a turn not in context is not a citation
    assert "Today's date is 2025-06-01" in llm.calls[0][0]["content"]


def test_agent_abstains_without_calling_the_model_when_memory_is_empty(embedder):
    llm = FakeLLM(lambda m: pytest.fail("no model call expected"))
    agent = build_agent(Retriever(Store(), embedder.embed), llm)
    s = agent.invoke({"question": "What is my sister's name?", "arm": "dense", "budget": 400})
    assert s["answer"] == ABSTAIN and s["abstained"]


def test_checkpointer_keeps_thread_history(tmp_path, sessions, embedder):
    store = build_memory(sessions, embedder, Extractor(FakeLLM(extraction_reply)))
    agent = build_agent(Retriever(store, embedder.embed), FakeLLM(answer_reply), checkpointer=sqlite_checkpointer(str(tmp_path / "cp.sqlite")))
    cfg = {"configurable": {"thread_id": "t1"}}
    agent.invoke({"question": "Where do I live?", "today": "2025-06-01T00:00", "arm": "graph", "budget": 300}, cfg)
    agent.invoke({"question": "Sister?", "today": "2025-06-01T00:00", "arm": "dense", "budget": 300}, cfg)
    assert agent.get_state(cfg).values["question"] == "Sister?"
    assert len(list(agent.get_state_history(cfg))) > 2


@pytest.fixture
def demo_dir(tmp_path, embedder):
    """A demo built with a scripted model and the hash embedder, recorded to a replay directory."""
    d = tmp_path / "demo"
    d.mkdir()
    history = {
        "today": "2025-06-01T09:00",
        "sessions": [{"date": dt, "turns": t} for dt, t in zip(DATES, RAW_SESSIONS)],
        "questions": ["Where do I live?", "What is my sister's name?"],
        "tight_budget": 120,
        "tight_questions": ["Where do I live?"],
    }
    (d / "history.json").write_text(json.dumps(history))

    def make_llm(model, cache_dir=None, mode="live"):
        llm = LLM(model, cache_dir=cache_dir, mode=mode)

        def post(body):  # stands in for the provider; responses are recorded to cache_dir as in a real build
            msgs = body["messages"]
            reply = extraction_reply if "long-term memory of a user" in msgs[0]["content"] else answer_reply
            return reply(msgs), {}

        llm._post = post
        return llm

    demo.build(d, embedder, "live", make_llm=make_llm)
    return d


def test_api_replays_recorded_answers_without_a_key(demo_dir, monkeypatch, embedder):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    before = sorted(p.name for p in demo_dir.iterdir())
    client = TestClient(create_app(demo_dir, mode=None))
    info = client.get("/api/demo").json()
    assert info["mode"] == "replay" and info["stats"]["facts"] == 6 and len(info["turns"]) == 6
    answers = []
    for _ in range(2):
        r = client.post("/api/ask", json={"question": "Where do I live?", "arm": "graph"})
        assert r.status_code == 200
        answers.append(r.json())
    a = answers[0]
    assert a["answer"] == answers[1]["answer"] and a["answer"].startswith("You live in Pune")
    assert any(t["cited"] and t["turn_id"] == "S03.1" for t in a["turns"])
    edges = {(e["source"], e["target"]): e for e in a["graph"]["edges"]}
    assert edges[("user", "pune")]["current"]
    assert ("user", "bengaluru") not in edges or not edges[("user", "bengaluru")]["current"]
    assert a["facts_in_context"] is True
    # dense arm: the subgraph shows facts from the retrieved turns, and none were in the context
    d = client.post("/api/ask", json={"question": "Where do I live?", "arm": "dense"}).json()
    assert d["facts_in_context"] is False
    # questions outside the recording, other budgets and bad arms are refused clearly
    assert client.post("/api/ask", json={"question": "Something new?"}).status_code == 409
    assert client.post("/api/ask", json={"question": "Where do I live?", "budget": 999}).status_code == 409
    assert client.post("/api/ask", json={"question": "Where do I live?", "arm": "bm25"}).status_code == 422
    hist = client.get(f"/api/thread/{a['thread_id']}").json()
    assert hist and hist[-1]["question"] == "Where do I live?"
    assert sorted(p.name for p in demo_dir.iterdir()) == before  # serving does not modify the demo files


def test_tight_presets_replay_at_their_own_budget(demo_dir, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(create_app(demo_dir, mode="replay"))
    presets = client.get("/api/demo").json()["presets"]
    assert {"question": "Where do I live?", "budget": 120, "tight": True} in presets
    for p in presets:
        r = client.post("/api/ask", json={"question": p["question"], "arm": "graph", "budget": p["budget"]})
        assert r.status_code == 200 and r.json()["budget"] == p["budget"]


def test_concurrent_requests_share_the_connections_safely(demo_dir, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(create_app(demo_dir, mode="replay"))

    def one(i):
        arm = ("dense", "hybrid", "graph")[i % 3]
        r = client.post("/api/ask", json={"question": "Where do I live?", "arm": arm})
        return r.status_code, client.get(f"/api/thread/{r.json()['thread_id']}").status_code, client.get("/api/demo").status_code

    with ThreadPoolExecutor(8) as pool:
        assert set(pool.map(one, range(24))) == {(200, 200, 200)}


def test_missing_tokenizer_is_a_clear_503(demo_dir, monkeypatch):
    from recallgraph import ingest

    def offline():
        raise ingest.TokenizerUnavailable("run `recallgraph warmup` once with network access")

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(create_app(demo_dir, mode="replay"))
    monkeypatch.setattr(ingest, "_encoding", offline)
    r = client.post("/api/ask", json={"question": "Where do I live?", "arm": "graph"})
    assert r.status_code == 503 and "warmup" in r.json()["detail"]


@pytest.mark.skipif(not (REPO_DEMO / "memory.db").exists(), reason="demo not built")
def test_committed_demo_replays_every_recorded_question(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    d = tmp_path / "demo"
    shutil.copytree(REPO_DEMO, d)
    client = TestClient(create_app(d, mode="replay"))
    info = client.get("/api/demo").json()
    for p in info["presets"]:
        answers = set()
        for arm in info["arms"]:
            r = client.post("/api/ask", json={"question": p["question"], "arm": arm, "budget": p["budget"]})
            assert r.status_code == 200, (p, arm, r.text)
            answers.add(r.json()["answer"])
        if p["tight"]:  # the tight presets are there to show the arms disagreeing
            assert len(answers) > 1, p
