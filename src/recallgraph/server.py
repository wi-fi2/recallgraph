"""FastAPI app: ask the demo memory a question and see the answer, the cited turns and the subgraph.

Mode "replay" (the default when GEMINI_API_KEY is unset) answers the preset questions from recorded
responses, with no API key and no model calls. It reads the tiktoken `cl100k_base` file from a local
cache; `recallgraph warmup` fills that cache once, after which replay needs no network at all.
Mode "live" answers any question with the live model; it loads the embedding model for questions
outside the preset list.

Requests are served from a thread pool, and the demo's Store and SqliteSaver share one sqlite3
connection each (`check_same_thread=False`), so every use of them holds one lock.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import threading
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import demo as demo_mod
from .agent import build_agent, sqlite_checkpointer
from .ingest import TokenizerUnavailable
from .llm import LLM, LLMError, ReplayMiss
from .retrieve import ARMS, GraphParams, Retriever

WEB_DIST = Path(os.environ.get("RECALLGRAPH_WEB_DIST", Path(__file__).resolve().parents[2] / "web" / "dist"))


class Ask(BaseModel):
    question: str = Field(min_length=1, max_length=500)
    arm: str = "graph"
    budget: int = Field(default=demo_mod.DEMO_BUDGET, ge=100, le=4000)
    thread_id: str | None = None


def subgraph(store, fact_ids: list[int], today: str) -> dict:
    nodes: dict[str, dict] = {}
    edges = []
    for fid in fact_ids:
        f = store.fact(fid)
        for key, name in ((f.subject, f.subject_name), (f.object, f.object_name)):
            nodes.setdefault(key, {"id": key, "label": name or key})
        end = store.valid_to(fid, today)
        edges.append(
            {
                "id": fid,
                "source": f.subject,
                "target": f.object,
                "relation": f.relation,
                "valid_from": f.valid_from[:10],
                "valid_to": end[:10] if end else None,
                "current": end is None or end > today,
                "source_turn": f.source_turn,
                "superseded_by": [n for n in store.superseded_by(fid, today) if n in fact_ids],
            }
        )
    return {"nodes": list(nodes.values()), "edges": edges}


def create_app(demo_dir: str | Path | None = None, mode: str | None = None, embedder=None) -> FastAPI:
    demo_dir = Path(demo_dir or demo_mod.DEMO_DIR)
    mode = mode or os.environ.get("RECALLGRAPH_MODE") or ("live" if os.environ.get("GEMINI_API_KEY") else "replay")
    work = Path(tempfile.mkdtemp(prefix="recallgraph-"))
    for name in ("history.json", "memory.db", "queries.json"):
        shutil.copy(demo_dir / name, work / name)  # the committed files stay untouched
    history, store, queries = demo_mod.load(work)
    fallback = None
    if embedder is not None:
        fallback = embedder.embed
    elif mode == "live":
        from .embed import make_embedder

        fallback = make_embedder("onnx").embed
    retriever = Retriever(store, demo_mod.PresetEmbed(queries, fallback), GraphParams())
    cache = Path(os.environ.get("RECALLGRAPH_CACHE", work / "cache")) / "llm"
    llm = LLM(demo_mod.ANSWER_MODEL, cache_dir=cache if mode == "live" else None, mode=mode, extra_dirs=[demo_dir / "replay"])
    agent = build_agent(retriever, llm, checkpointer=sqlite_checkpointer(str(work / "checkpoints.sqlite")))
    today = history["today"]
    presets = demo_mod.presets(history)
    lock = threading.Lock()  # guards the shared sqlite3 connections (store and checkpointer)

    app = FastAPI(title="recallgraph demo")

    @app.get("/api/demo")
    def info():
        with lock:
            turns = [{"label": c.session, "turn_id": c.turn_id, "date": c.date[:10], "role": c.role, "text": c.text} for c in store.all_chunks()]
            stats = store.stats()
        return {
            "mode": mode,
            "today": today,
            "questions": history["questions"],
            "presets": presets,
            "arms": list(ARMS),
            "budget": demo_mod.DEMO_BUDGET,
            "model": llm.label,
            "stats": stats,
            "turns": turns,
        }

    @app.post("/api/ask")
    def ask(req: Ask):
        if req.arm not in ARMS:
            raise HTTPException(422, f"arm must be one of {list(ARMS)}")
        if mode == "replay" and req.question not in queries:
            raise HTTPException(409, "Replay mode answers the recorded questions only. Set GEMINI_API_KEY to ask your own.")
        thread = req.thread_id or uuid.uuid4().hex
        with lock:
            try:
                s = agent.invoke(
                    {"question": req.question, "today": today, "arm": req.arm, "budget": req.budget},
                    {"configurable": {"thread_id": thread}},
                )
            except ReplayMiss as e:
                raise HTTPException(409, "No recorded answer for this question, arm and budget (replay mode uses each preset's budget).") from e
            except LLMError as e:
                raise HTTPException(502, str(e)) from e
            except TokenizerUnavailable as e:
                raise HTTPException(503, str(e)) from e
            cited = set(s.get("citations", []))
            turns = []
            for rowid in s.get("chunk_ids", []):
                c = store.chunk(rowid)
                turns.append({"turn_id": c.turn_id, "date": c.date[:10], "role": c.role, "text": c.text, "cited": c.turn_id in cited})
            turns.sort(key=lambda t: (t["date"], int(t["turn_id"].split(".")[0][1:]), int(t["turn_id"].split(".")[1])))
            fact_ids = list(s.get("fact_ids", []))
            if not fact_ids:  # chunk-only arms: show what the graph holds about the retrieved turns
                for t in dict.fromkeys(t["turn_id"] for t in turns):
                    fact_ids += store.facts_of_turn(t)
            graph = subgraph(store, fact_ids, today)
        return {
            "thread_id": thread,
            "question": req.question,
            "arm": req.arm,
            "budget": req.budget,
            "answer": s["answer"],
            "abstained": s["abstained"],
            "citations": s["citations"],
            "invalid_citations": s["invalid_citations"],
            "turns": turns,
            "graph": graph,
            "facts_in_context": bool(s.get("fact_ids")),
        }

    @app.get("/api/thread/{thread_id}")
    def thread(thread_id: str):
        out = []
        with lock:
            for snap in agent.get_state_history({"configurable": {"thread_id": thread_id}}):
                v = snap.values
                if v.get("answer") and not snap.next:
                    out.append({"question": v["question"], "arm": v.get("arm"), "answer": v["answer"]})
        return list(reversed(out))

    if WEB_DIST.exists():
        app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/")
        def index():
            return FileResponse(WEB_DIST / "index.html")

    return app
