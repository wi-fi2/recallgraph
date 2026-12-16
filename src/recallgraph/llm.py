"""Chat-completion client with a content-hash disk cache and a replay mode.

Every response is stored under the hash of (model, messages, parameters), so a rerun costs nothing.
In replay mode the client never touches the network: a request that is not in the cache raises
ReplayMiss. The demo and CI run this way with no API key.

API keys are read from environment variables at call time (GEMINI_API_KEY, GROQ_API_KEY). They are
never written to the cache, which holds only the request body and the response text.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/chat/completions", "GEMINI_API_KEY"),
    "groq": ("https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY"),
    "ollama": ("http://localhost:11434/v1/chat/completions", None),
}


class ReplayMiss(KeyError):
    """A replay-mode request had no recorded response."""


class LLMError(RuntimeError):
    pass


class QuotaExhausted(LLMError):
    """The provider's daily quota for this model is used up; retrying today will not help."""


def load_env_file(path: str | Path) -> list[str]:
    """Put KEY=VALUE lines from a dotenv file into os.environ (this process only). Returns the names set."""
    names = []
    for line in Path(path).expanduser().read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            names.append(k)
    return names


def request_key(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


log = logging.getLogger("recallgraph.llm")

_THOUGHT = re.compile(r"<thought>.*?</thought>", re.S)


def clean_text(text: str) -> str:
    """Drop reasoning blocks some open models put in the message content."""
    text = _THOUGHT.sub("", text)
    if "<thought>" in text:  # unterminated block: keep what follows the last closing marker, if any
        text = text.split("</thought>")[-1] if "</thought>" in text else ""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


@dataclass
class Usage:
    calls: int = 0
    cached: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


class LLM:
    def __init__(
        self,
        model: str,
        provider: str = "gemini",
        cache_dir: str | Path | None = None,
        mode: str = "live",
        rpm: float | None = None,
        reasoning_effort: str | None = "minimal",
        max_retries: int = 6,
        extra_dirs: list[str | Path] = (),
    ):
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}")
        if mode not in ("live", "replay"):
            raise ValueError("mode must be 'live' or 'replay'")
        self.model, self.provider, self.mode = model, provider, mode
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.read_dirs = [d for d in [self.cache_dir, *map(Path, extra_dirs)] if d]
        self.min_interval = 60.0 / rpm if rpm else 0.0
        self.reasoning_effort = reasoning_effort if provider == "gemini" else None
        self.max_retries = max_retries
        self.usage = Usage()
        self._last = 0.0
        self._lock = threading.Lock()
        self._client = None

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"

    def body(self, messages: list[dict], max_tokens: int, json_mode: bool, temperature: float) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        return body

    def _cache_path(self, d: Path, key: str) -> Path:
        return d / key[:2] / f"{key}.json"

    def lookup(self, key: str) -> str | None:
        for d in self.read_dirs:
            p = self._cache_path(d, key)
            if p.exists():
                return json.loads(p.read_text())["response"]
        return None

    def complete(self, messages: list[dict], max_tokens: int = 1024, json_mode: bool = False, temperature: float = 0.0) -> str:
        body = self.body(messages, max_tokens, json_mode, temperature)
        key = request_key(body)
        hit = self.lookup(key)
        if hit is not None:
            self.usage.cached += 1
            return hit
        if self.mode == "replay":
            raise ReplayMiss(key)
        text, usage = self._post(body)
        self.usage.calls += 1
        self.usage.prompt_tokens += usage.get("prompt_tokens", 0) or 0
        self.usage.completion_tokens += usage.get("completion_tokens", 0) or 0
        if self.cache_dir:
            p = self._cache_path(self.cache_dir, key)
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps({"request": body, "response": text, "usage": usage, "created": time.time()}, ensure_ascii=False))
            tmp.rename(p)
        return text

    def _post(self, body: dict) -> tuple[str, dict]:
        import httpx

        url, key_env = PROVIDERS[self.provider]
        if self.provider == "ollama":
            url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if key_env:
            api_key = os.environ.get(key_env)
            if not api_key:
                raise LLMError(f"{key_env} is not set (needed for {self.label}); use replay mode to run without keys")
            headers["Authorization"] = f"Bearer {api_key}"
        if self._client is None:
            # RECALLGRAPH_IPV4=1 binds to IPv4, for networks where IPv6 connects stall: every new connection
            # otherwise waits for the IPv6 attempt to time out before falling back.
            transport = httpx.HTTPTransport(local_address="0.0.0.0") if os.environ.get("RECALLGRAPH_IPV4") == "1" else None
            self._client = httpx.Client(timeout=httpx.Timeout(240, connect=20), transport=transport)
        last_err = ""
        for attempt in range(self.max_retries + 1):
            with self._lock:
                wait = self._last + self.min_interval - time.monotonic()
                if wait > 0:
                    time.sleep(wait)
                self._last = time.monotonic()
            try:
                r = self._client.post(url, json=body, headers=headers)
            except httpx.HTTPError as e:
                last_err = repr(e)
                log.warning("%s attempt %d: %s", self.label, attempt + 1, last_err)
                time.sleep(min(60, 2**attempt))
                continue
            if r.status_code == 429 and ("PerDay" in r.text or "per day" in r.text):
                raise QuotaExhausted(f"{self.label}: daily quota exhausted")
            if r.status_code in (429, 500, 502, 503, 504):
                last_err = f"{r.status_code}: {r.text[:300]}"
                log.warning("%s attempt %d: HTTP %s", self.label, attempt + 1, r.status_code)
                retry_after = r.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else min(60, 5 * 2**attempt)
                time.sleep(min(delay, 90))
                continue
            if r.status_code != 200:
                raise LLMError(f"{self.label} HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            data = data[0] if isinstance(data, list) else data
            try:
                text = data["choices"][0]["message"].get("content") or ""
            except (KeyError, IndexError) as e:
                raise LLMError(f"{self.label} unexpected response: {str(data)[:500]}") from e
            return clean_text(text), data.get("usage") or {}
        raise LLMError(f"{self.label} gave up after {self.max_retries + 1} attempts: {last_err}")


def parse_json(text: str):
    """The first JSON object or array in a model reply (tolerates code fences and prose around it)."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    dec = json.JSONDecoder()
    for i, ch in enumerate(text):
        if ch in "{[":
            try:
                return dec.raw_decode(text[i:])[0]
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in reply: {text[:200]!r}")
