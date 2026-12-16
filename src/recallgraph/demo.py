"""The demo: a small made-up history, its prebuilt memory, and recorded LLM responses.

`build` makes demo/memory.db (chunks, facts and vectors) and demo/queries.json (the preset questions
with their query vectors), and records every LLM response it needs in demo/replay/. Serving then
needs no API key and no embedding model for the preset questions: retrieval runs for real on the
stored vectors, and the answer comes from the recording.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from .agent import build_agent
from .embed import Embedder
from .extract import Extractor
from .ingest import build_sessions
from .llm import LLM
from .memory import build_memory
from .retrieve import ARMS, GraphParams, Retriever
from .store import Store

DEMO_DIR = Path(os.environ.get("RECALLGRAPH_DEMO_DIR", Path(__file__).resolve().parents[2] / "demo"))
DEMO_BUDGET = 400


def presets(h: dict) -> list[dict]:
    """Every recorded (question, budget) pair: the preset questions at the demo budget, then the
    "tight" ones at a small budget, where the arms' contexts differ the most."""
    out = [{"question": q, "budget": DEMO_BUDGET, "tight": False} for q in h["questions"]]
    out += [{"question": q, "budget": h["tight_budget"], "tight": True} for q in h.get("tight_questions", [])]
    return out


ANSWER_MODEL = "gemini-3.1-flash-lite"
EXTRACT_MODEL = "gemini-3.5-flash-lite"


def load_history(path: str | Path):
    h = json.loads(Path(path).read_text())
    sessions, _ = build_sessions([s["turns"] for s in h["sessions"]], [s["date"] for s in h["sessions"]])
    return h, sessions


def build(demo_dir: str | Path, embedder: Embedder, mode: str = "live", make_llm=LLM) -> dict:
    """Build the demo memory and record answers for every preset (question and budget) and arm."""
    d = Path(demo_dir)
    h, sessions = load_history(d / "history.json")
    replay = d / "replay"
    extract_llm = make_llm(EXTRACT_MODEL, cache_dir=replay, mode=mode)
    db = d / "memory.db"
    if db.exists():
        db.unlink()
    store = build_memory(sessions, embedder, Extractor(extract_llm), path=str(db))
    queries = {p["question"]: embedder.embed([p["question"]])[0].round(7).tolist() for p in presets(h)}
    (d / "queries.json").write_text(json.dumps(queries))
    answer_llm = make_llm(ANSWER_MODEL, cache_dir=replay, mode=mode)
    agent = build_agent(Retriever(store, PresetEmbed(queries, embedder.embed), GraphParams()), answer_llm)
    answers = {}
    for p in presets(h):
        for arm in ARMS:
            s = agent.invoke({"question": p["question"], "today": h["today"], "arm": arm, "budget": p["budget"]})
            answers[f"{arm} @ {p['budget']}: {p['question']}"] = s["answer"]
    return {"store": store.stats(), "answers": answers}


class PresetEmbed:
    """Query embedding: stored vectors for preset questions, a real embedder (if any) for the rest."""

    def __init__(self, presets: dict[str, list[float]], fallback=None):
        self.presets = {k: np.asarray(v, dtype=np.float32) for k, v in presets.items()}
        self.fallback = fallback

    def __call__(self, texts: list[str]) -> np.ndarray:
        out = []
        for t in texts:
            if t in self.presets:
                out.append(self.presets[t])
            elif self.fallback is not None:
                out.append(self.fallback([t])[0])
            else:
                raise KeyError("no embedding model loaded for a question outside the recorded set")
        return np.stack(out)


def load(demo_dir: str | Path) -> tuple[dict, Store, dict]:
    d = Path(demo_dir)
    h = json.loads((d / "history.json").read_text())
    store = Store(str(d / "memory.db"))
    queries = json.loads((d / "queries.json").read_text())
    return h, store, queries
