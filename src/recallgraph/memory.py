"""Build one user's memory (a Store) from timestamped sessions."""

from __future__ import annotations

from .embed import Embedder
from .extract import Extractor, add_sessions_facts
from .ingest import Session, chunk_sessions
from .store import Store


def build_memory(sessions: list[Session], embedder: Embedder, extractor: Extractor | None = None, path: str = ":memory:") -> Store:
    """Chunk and embed every turn; if an extractor is given, extract facts and link supersession."""
    store = Store(path)
    chunks = chunk_sessions(sessions)
    vecs = embedder.embed([c.text for c in chunks]) if chunks else None
    store.add_chunks(chunks, vecs)
    if extractor is not None:
        raw = extractor.extract(sessions)
        add_sessions_facts(store, sessions, raw)
        store.index_facts(embedder.embed)
    return store
