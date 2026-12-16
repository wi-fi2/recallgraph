"""Sentence embeddings with an on-disk cache keyed by content hash.

The model is all-MiniLM-L6-v2 (384 dims, mean pooling, L2-normalised). Two backends compute it:

- "onnx": onnxruntime on CPU, weights downloaded once to the model cache. Every reported result
  used this backend.
- "ollama": the same model served by a local Ollama (`all-minilm`), faster on Apple GPUs. Its
  vectors have not been checked against the onnx ones, so it caches under its own keys and the two
  never mix. An eval uses one backend for documents and queries alike.

"hash" is a deterministic bag-of-words embedder with no model, for tests.
"""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import threading
from pathlib import Path

import numpy as np

DIM = 384
ONNX_REPO = "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main"
ONNX_FILES = {"model.onnx": "onnx/model.onnx", "tokenizer.json": "tokenizer.json"}
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


def default_cache_dir() -> Path:
    return Path(os.environ.get("RECALLGRAPH_CACHE", Path.cwd() / "data" / "cache"))


def default_model_dir() -> Path:
    return Path(os.environ.get("RECALLGRAPH_MODELS", Path.cwd() / "data" / "models" / "minilm"))


class Embedder:
    name = "base"
    max_tokens = 256

    def __init__(self, cache_path: str | Path | None = None):
        self._db = None
        self._lock = threading.Lock()
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(str(cache_path), check_same_thread=False)
            self._db.execute("create table if not exists emb (key text primary key, vec blob)")

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{self.name}\0{text}".encode()).hexdigest()

    def _compute(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def embed(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """Embeddings for texts, as a float32 array of shape (n, DIM), rows unit-normalised."""
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        missing: dict[str, list[int]] = {}
        for i, t in enumerate(texts):
            k = self._key(t)
            row = None
            if self._db is not None:
                with self._lock:
                    row = self._db.execute("select vec from emb where key = ?", (k,)).fetchone()
            if row:
                out[i] = np.frombuffer(row[0], dtype=np.float32)
            else:
                missing.setdefault(k, []).append(i)
        keys = sorted(missing, key=lambda k: len(texts[missing[k][0]]))  # similar lengths per batch: less padding
        for b in range(0, len(keys), batch_size):
            batch = keys[b : b + batch_size]
            vecs = self._compute([texts[missing[k][0]] for k in batch])
            vecs = vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
            for k, v in zip(batch, vecs):
                for i in missing[k]:
                    out[i] = v
            if self._db is not None:
                with self._lock:
                    self._db.executemany(
                        "insert or replace into emb values (?, ?)", [(k, v.astype(np.float32).tobytes()) for k, v in zip(batch, vecs)]
                    )
                    self._db.commit()
        return out


class HashEmbedder(Embedder):
    """Deterministic hashed bag of words. No model; for tests and offline smoke runs only."""

    name = "hash-bow-v1"

    def _compute(self, texts):
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                h = int(hashlib.md5(w.encode()).hexdigest()[:8], 16)
                out[i, h % DIM] += 1.0 if (h >> 20) & 1 else -1.0
            if not out[i].any():
                out[i, 0] = 1.0
        return out


def ensure_onnx_model(model_dir: Path) -> Path:
    import httpx

    model_dir.mkdir(parents=True, exist_ok=True)
    for local, remote in ONNX_FILES.items():
        dest = model_dir / local
        if dest.exists():
            continue
        tmp = dest.with_suffix(".part")
        with httpx.stream("GET", f"{ONNX_REPO}/{remote}", follow_redirects=True, timeout=120) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for block in r.iter_bytes(1 << 20):
                    f.write(block)
        tmp.rename(dest)
    return model_dir


class OnnxEmbedder(Embedder):
    name = "all-MiniLM-L6-v2"

    def __init__(self, cache_path=None, model_dir: str | Path | None = None, threads: int = 4):
        super().__init__(cache_path)
        import onnxruntime as ort
        from tokenizers import Tokenizer

        d = ensure_onnx_model(Path(model_dir) if model_dir else default_model_dir())
        self.tok = Tokenizer.from_file(str(d / "tokenizer.json"))
        self.tok.enable_truncation(self.max_tokens)
        self.tok.enable_padding()
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.intra_op.allow_spinning", "0")  # spinning threads hurt on a shared machine
        self.sess = ort.InferenceSession(str(d / "model.onnx"), so, providers=["CPUExecutionProvider"])

    def _compute(self, texts):
        enc = self.tok.encode_batch(texts)
        ids = np.array([e.ids for e in enc], dtype=np.int64)
        mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
        hidden = self.sess.run(None, {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)})[0]
        m = mask[..., None].astype(np.float32)
        return (hidden * m).sum(1) / np.maximum(m.sum(1), 1e-9)


class OllamaEmbedder(Embedder):
    name = "ollama:all-minilm"  # own cache keys: not checked to match the onnx vectors

    def __init__(self, cache_path=None, base_url: str | None = None, model: str = "all-minilm"):
        super().__init__(cache_path)
        import httpx

        self.url = (base_url or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/") + "/api/embed"
        self.model = model
        self.client = httpx.Client(timeout=300)

    def _compute(self, texts):
        r = self.client.post(self.url, json={"model": self.model, "input": texts, "truncate": True})
        r.raise_for_status()
        return np.array(r.json()["embeddings"], dtype=np.float32)


def make_embedder(kind: str = "onnx", cache_path: str | Path | None = "default") -> Embedder:
    if cache_path == "default":
        cache_path = default_cache_dir() / "embeddings.sqlite"
    if kind == "hash":
        return HashEmbedder(cache_path)
    if kind == "ollama":
        return OllamaEmbedder(cache_path)
    if kind == "onnx":
        return OnnxEmbedder(cache_path)
    raise ValueError(f"unknown embedder {kind!r}")
