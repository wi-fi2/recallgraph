"""Timestamped chat sessions -> turns -> chunks.

A chunk is one turn, or a piece of a long turn. Every chunk carries the session date, so the
packed context can show when something was said. Session ids shown to models are neutral labels
(S01, S02, ... in date order); the original dataset ids never reach a prompt.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

MAX_CHUNK_TOKENS = 200


class TokenizerUnavailable(RuntimeError):
    """The cl100k_base file is not cached and could not be downloaded."""


def tiktoken_cache_dir() -> Path:
    """Where tiktoken keeps cl100k_base: $TIKTOKEN_CACHE_DIR, else ~/.cache/recallgraph/tiktoken
    (tiktoken's own default is a temp folder that the OS may clear)."""
    return Path(os.environ.get("TIKTOKEN_CACHE_DIR") or Path.home() / ".cache" / "recallgraph" / "tiktoken")


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    os.environ["TIKTOKEN_CACHE_DIR"] = str(tiktoken_cache_dir())
    try:
        return tiktoken.get_encoding("cl100k_base")
    except Exception as e:  # noqa: BLE001 - offline with a cold cache shows up as many error types
        raise TokenizerUnavailable(
            f"tiktoken could not load cl100k_base from {tiktoken_cache_dir()} ({type(e).__name__}); run `recallgraph warmup` once with network access"
        ) from e


def count_tokens(text: str) -> int:
    """Tokens as counted by the cl100k_base BPE (the unit of every budget in this repo)."""
    return len(_encoding().encode(text, disallowed_special=()))


@dataclass
class Turn:
    session: str  # neutral label, e.g. "S07"
    idx: int
    role: str
    content: str
    date: str  # ISO date-time of the session, e.g. "2023-05-20T02:21"

    @property
    def turn_id(self) -> str:
        return f"{self.session}.{self.idx}"


@dataclass
class Session:
    label: str
    date: str
    turns: list[Turn] = field(default_factory=list)


@dataclass
class Chunk:
    chunk_id: str
    turn_id: str
    session: str
    role: str
    date: str
    text: str
    part: int = 1
    parts: int = 1

    def render(self) -> str:
        part = f" part {self.part}/{self.parts}" if self.parts > 1 else ""
        return f"[{self.turn_id}{part} | {self.date[:10]} | {self.role}] {self.text}"

    @property
    def tokens(self) -> int:
        return count_tokens(self.render())


def parse_date(raw: str) -> str:
    """'2023/05/20 (Sat) 02:21' (LongMemEval) or an ISO string -> '2023-05-20T02:21'."""
    raw = raw.strip()
    m = re.match(r"(\d{4})[/-](\d{2})[/-](\d{2})(?:\s*\(\w+\))?(?:[ T](\d{2}):(\d{2}))?", raw)
    if not m:
        raise ValueError(f"unrecognised date: {raw!r}")
    y, mo, d, hh, mm = m.groups()
    return f"{y}-{mo}-{d}T{hh or '00'}:{mm or '00'}"


def weekday(iso: str) -> str:
    return datetime.fromisoformat(iso).strftime("%a")


def build_sessions(raw_sessions: list[list[dict]], dates: list[str]) -> tuple[list[Session], list[int]]:
    """Order sessions by date and give them neutral labels.

    Returns the sessions and, for each, its index in the input (so a scorer can map labels back to
    dataset ids without the ids entering the memory).
    """
    order = sorted(range(len(raw_sessions)), key=lambda i: (parse_date(dates[i]), i))
    width = max(2, len(str(len(order))))
    sessions = []
    for n, i in enumerate(order, start=1):
        label = f"S{n:0{width}d}"
        iso = parse_date(dates[i])
        turns = [Turn(label, j + 1, t["role"], t["content"], iso) for j, t in enumerate(raw_sessions[i])]
        sessions.append(Session(label, iso, turns))
    return sessions, order


def _split_text(text: str, max_tokens: int) -> list[str]:
    """Split on sentence ends, then on words, so no piece exceeds max_tokens (BPE count)."""
    if count_tokens(text) <= max_tokens:
        return [text]
    sentences = re.split(r"(?<=[.!?\n])\s+", text)
    pieces, cur = [], ""
    for s in sentences:
        cand = f"{cur} {s}".strip() if cur else s
        if count_tokens(cand) <= max_tokens:
            cur = cand
            continue
        if cur:
            pieces.append(cur)
        if count_tokens(s) <= max_tokens:
            cur = s
        else:  # one very long sentence: cut by words
            words, cur = s.split(), ""
            for w in words:
                cand = f"{cur} {w}".strip()
                if count_tokens(cand) > max_tokens and cur:
                    pieces.append(cur)
                    cur = w
                else:
                    cur = cand
    if cur:
        pieces.append(cur)
    return pieces


def chunk_sessions(sessions: list[Session], max_tokens: int = MAX_CHUNK_TOKENS) -> list[Chunk]:
    chunks = []
    for s in sessions:
        for t in s.turns:
            pieces = _split_text(t.content, max_tokens) if t.content.strip() else []
            for k, text in enumerate(pieces, start=1):
                cid = t.turn_id if len(pieces) == 1 else f"{t.turn_id}/{k}"
                chunks.append(Chunk(cid, t.turn_id, t.session, t.role, t.date, text, k, len(pieces)))
    return chunks
