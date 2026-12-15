"""Scoring that needs no LLM, and paired bootstrap intervals."""

from __future__ import annotations

import numpy as np


def all_gold_recall(retrieved_turns: list[str] | set[str], gold_turns: list[str]) -> float | None:
    """1.0 if every gold evidence turn has a chunk in the packed context, else 0.0. None without gold."""
    if not gold_turns:
        return None
    got = set(retrieved_turns)
    return 1.0 if all(t in got for t in gold_turns) else 0.0


def any_gold_recall(retrieved_turns, gold_turns) -> float | None:
    if not gold_turns:
        return None
    got = set(retrieved_turns)
    return 1.0 if any(t in got for t in gold_turns) else 0.0


def gold_fraction(retrieved_turns, gold_turns) -> float | None:
    if not gold_turns:
        return None
    got = set(retrieved_turns)
    return sum(t in got for t in gold_turns) / len(gold_turns)


def bootstrap_mean(x: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap interval."""
    a = np.asarray(x, dtype=float)
    if len(a) == 0:
        return (float("nan"),) * 3
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), size=(n, len(a)))].mean(1)
    return float(a.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def paired_bootstrap(a: list[float], b: list[float], n: int = 10000, seed: int = 0) -> dict:
    """Mean of (a - b) over paired items with a 95% interval, resampling items with replacement.

    Also returns the share of resamples where the difference is <= 0 (a one-sided bootstrap p).
    """
    x, y = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if x.shape != y.shape:
        raise ValueError("paired samples must have the same length")
    if len(x) == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p_le_0": float("nan"), "n": 0}
    d = x - y
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n, len(d)))].mean(1)
    return {
        "diff": float(d.mean()),
        "lo": float(np.percentile(means, 2.5)),
        "hi": float(np.percentile(means, 97.5)),
        "p_le_0": float((means <= 0).mean()),
        "n": int(len(d)),
        "wins": int((d > 0).sum()),
        "losses": int((d < 0).sum()),
    }
