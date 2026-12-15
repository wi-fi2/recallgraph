"""The answering agent: a LangGraph StateGraph, retrieve -> answer with citations, or abstain.

State is checkpointed with SqliteSaver when a checkpointer is given (the web demo keeps one thread
per browser session, so earlier questions and answers can be read back).
"""

from __future__ import annotations

import re
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .llm import LLM
from .retrieve import Retriever

ABSTAIN = "I don't know."

SYSTEM = """You answer a user's question about their own past, using only the memory below: facts and
excerpts from earlier conversations, each tagged with a turn id such as [S07.3] and a date.
Today's date is {today}.

- Answer briefly and directly. After each claim, cite the supporting turn ids in square brackets,
  e.g. [S07.3].
- When information changed over time, the most recent applies unless the question asks about the
  past. Facts marked "superseded" are no longer true.
- For questions about dates, durations or order, work from the dates shown.
- If the memory does not contain the answer, reply exactly: I don't know."""

CITE = re.compile(r"\[(S\d+\.\d+)(?:/\d+)?(?:[^\]]*)\]")
CITE_ANY = re.compile(r"S\d+\.\d+")


class AgentState(TypedDict, total=False):
    question: str
    today: str
    arm: str
    budget: int
    context: str
    turn_ids: list[str]
    fact_ids: list[int]
    chunk_ids: list[int]
    answer: str
    citations: list[str]
    invalid_citations: list[str]
    abstained: bool


def parse_citations(text: str) -> list[str]:
    out = []
    for m in re.finditer(r"\[([^\]]+)\]", text):
        for c in CITE_ANY.findall(m.group(1)):
            if c not in out:
                out.append(c)
    return out


def is_abstention(text: str) -> bool:
    t = text.strip().lower().replace("’", "'")
    return t.startswith("i don't know") or t.startswith("i do not know")


def build_agent(retriever: Retriever, llm: LLM, checkpointer=None):
    def retrieve(state: AgentState) -> AgentState:
        r = retriever.retrieve(state.get("arm", "graph"), state["question"], state.get("budget", 1024), state.get("today"))
        return {"context": r.context, "turn_ids": r.turn_ids, "fact_ids": r.fact_ids, "chunk_ids": r.chunk_ids}

    def answer(state: AgentState) -> AgentState:
        msgs = [
            {"role": "system", "content": SYSTEM.format(today=(state.get("today") or "unknown")[:10])},
            {"role": "user", "content": f"Memory:\n{state['context']}\n\nQuestion: {state['question']}"},
        ]
        text = llm.complete(msgs, max_tokens=400)
        allowed = set(state.get("turn_ids", []))
        for fid in state.get("fact_ids", []):
            allowed.add(retriever.store.fact(fid).source_turn)
        cites = parse_citations(text)
        return {
            "answer": text.strip(),
            "citations": [c for c in cites if c in allowed],
            "invalid_citations": [c for c in cites if c not in allowed],
            "abstained": is_abstention(text),
        }

    def abstain(state: AgentState) -> AgentState:
        return {"answer": ABSTAIN, "citations": [], "invalid_citations": [], "abstained": True}

    g = StateGraph(AgentState)
    g.add_node("retrieve", retrieve)
    g.add_node("answer", answer)
    g.add_node("abstain", abstain)
    g.add_edge(START, "retrieve")
    g.add_conditional_edges("retrieve", lambda s: "answer" if s.get("turn_ids") or s.get("fact_ids") else "abstain", ["answer", "abstain"])
    g.add_edge("answer", END)
    g.add_edge("abstain", END)
    return g.compile(checkpointer=checkpointer)


def sqlite_checkpointer(path: str):
    import sqlite3

    from langgraph.checkpoint.sqlite import SqliteSaver

    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
