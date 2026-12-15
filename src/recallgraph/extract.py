"""LLM extraction of dated (subject, relation, object) facts, plus simple entity resolution.

Only user turns are sent (the cost of extracting the assistant's long replies was out of reach on
free tiers; facts the assistant stated are found by the chunk arms instead). Each user turn is cut
to USER_TURN_TOKENS tokens. Sessions are batched into one request up to BATCH_TOKENS tokens.

Raw extractions are cached per session (keyed by the session's content, the prompt version and the
model), so a session shared by many histories is extracted once, and the LLM client caches every
response as well.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from .ingest import Session, count_tokens, weekday
from .llm import LLM, QuotaExhausted, ReplayMiss, parse_json
from .store import Fact, Store, norm_time

PROMPT_VERSION = "v4"
USER_TURN_TOKENS = 400
BATCH_TOKENS = 20000

SYSTEM = """You build a long-term memory of a user from their chat history with an assistant.
From the USER messages below, extract every fact about the user's life, including small specific
details: who they are, people and pets, places, possessions, jobs, education, health, habits,
preferences and plans, and events: what they did, bought, made, read, watched, visited or attended,
with whom, when, how many and for how much. Skip the task they ask the assistant to do and anything
with no personal information. Never extract facts about the assistant.

Return JSON: {"facts": [{"turn": "S07.3", "subject": "user", "relation": "lives_in", "object": "Pune",
"valid_from": "2023-05-20", "valid_to": null, "exclusive": true}, ...]}

Rules:
- subject: "user" for the user; otherwise a short name for the entity as the user names it
  ("Max" for "my dog Max", "user's car" for an unnamed car, "Costa Rica trip" for a trip).
- relation: lowercase snake_case naming the attribute or action. Prefer: lives_in, works_at,
  job_title, studies_at, degree, owns, has_pet, family_member, partner, friend, hobby, likes,
  dislikes, visited, attended, bought, price, worth, packed, read, watched, made, uses, plans_to,
  goal, health_condition, diet, personal_best_<event>, count_<thing>, status_<thing>. Name the
  attribute, not the change: a move is lives_in with a new valid_from.
- object: the value, verbatim when it is a name, number, time, price or amount ("27:12", "7 shirts",
  "$350", "triple what the user paid").
- exclusive: true when the subject has one value of this relation at a time, so a new value replaces
  the old one (where they live or work, a job title, a personal best, a current count, price or
  status). false when values accumulate (visited, likes, owns, attended, bought).
- valid_from: YYYY-MM-DD when the fact became true or the event happened. Resolve "last week",
  "two months ago" and weekdays against the session date. If unknown, use the session date.
- valid_to: YYYY-MM-DD only if the user says it stopped being true; otherwise null.
- One fact per item. Keep dates, numbers and names exactly as the user gave them.
If a batch has no personal facts, return {"facts": []}."""


def session_key(s: Session, model: str) -> str:
    payload = json.dumps([PROMPT_VERSION, model, s.date, [(t.role, t.content) for t in s.turns]], ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _clip(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    words = text.split()
    lo, hi = 0, len(words)
    while lo < hi:  # longest word prefix that fits
        mid = (lo + hi + 1) // 2
        if count_tokens(" ".join(words[:mid])) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return " ".join(words[:lo]) + " ..."


def render_session(s: Session) -> str:
    lines = [f"Session {s.label} ({s.date[:10]}, {weekday(s.date)})"]
    for t in s.turns:
        if t.role == "user" and t.content.strip():
            lines.append(f"[{t.turn_id}] {_clip(t.content.strip(), USER_TURN_TOKENS)}")
    return "\n".join(lines) if len(lines) > 1 else ""


def batches(sessions: list[Session], max_tokens: int = BATCH_TOKENS) -> list[list[Session]]:
    out, cur, size = [], [], 0
    for s in sessions:
        text = render_session(s)
        if not text:
            continue
        n = count_tokens(text)
        if cur and size + n > max_tokens:
            out.append(cur)
            cur, size = [], 0
        cur.append(s)
        size += n
    if cur:
        out.append(cur)
    return out


class Extractor:
    def __init__(self, llm: LLM, cache_dir: str | Path | None = None):
        self.llm = llm
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.failures: list[str] = []

    def _cached(self, s: Session) -> list[dict] | None:
        if not self.cache_dir:
            return None
        p = self.cache_dir / f"{session_key(s, self.llm.model)}.json"
        return json.loads(p.read_text()) if p.exists() else None

    def is_cached(self, s: Session) -> bool:
        """True if extracting this session needs no LLM call."""
        return not render_session(s) or self._cached(s) is not None

    def _save(self, s: Session, raw: list[dict]) -> None:
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            p = self.cache_dir / f"{session_key(s, self.llm.model)}.json"
            p.write_text(json.dumps(raw, ensure_ascii=False))

    def extract(self, sessions: list[Session]) -> dict[str, list[dict]]:
        """Raw fact dicts per session label. Sessions whose extraction failed map to []."""
        out: dict[str, list[dict]] = {}
        todo = []
        for s in sessions:
            hit = self._cached(s)
            if hit is not None:
                out[s.label] = hit
            else:
                todo.append(s)
        for batch in batches(todo):
            prompt = "\n\n".join(render_session(s) for s in batch)
            try:
                reply = self.llm.complete(
                    [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], max_tokens=16384, json_mode=True
                )
                facts = parse_json(reply)
                facts = facts.get("facts", []) if isinstance(facts, dict) else facts
            except (ReplayMiss, QuotaExhausted):
                raise
            except Exception as e:  # a bad batch is recorded, not fatal
                self.failures.append(f"{','.join(s.label for s in batch)}: {e!r}"[:300])
                for s in batch:
                    out[s.label] = []
                continue
            by_session: dict[str, list[dict]] = {s.label: [] for s in batch}
            width = len(batch[0].label) - 1
            for f in facts if isinstance(facts, list) else []:
                m = re.match(r"\s*S?(\d+)\.(\d+)", str(f.get("turn", ""))) if isinstance(f, dict) else None
                if m:  # accept "S7.3" for "S07.3"
                    label = f"S{int(m.group(1)):0{width}d}"
                    if label in by_session:
                        by_session[label].append({**f, "turn": f"{label}.{int(m.group(2))}"})
            for s in batch:
                out[s.label] = by_session[s.label]
                self._save(s, by_session[s.label])
        for s in sessions:
            out.setdefault(s.label, [])
        return out


# ---- normalisation and entity resolution -----------------------------------------------------------

FIRST_PERSON = {"user", "i", "me", "myself", "the user", "user's self"}
DETERMINERS = {"my", "the", "a", "an", "our", "user's", "users", "his", "her", "their"}
RELATION_FILLER = {"has", "have", "is", "current", "the", "of", "a", "an", "user", "users"}


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "is", "us")):
        return w[:-1]
    return w


def entity_key(name: str) -> str:
    """Normalised entity key: first person -> 'user'; lowercase; no determiners; crude singular."""
    n = re.sub(r"\s+", " ", str(name).strip().lower())
    if n in FIRST_PERSON:
        return "user"
    toks = re.findall(r"[a-z0-9:.'/+-]+", n)
    toks = [t.strip(".'") for t in toks if t.strip(".'")]
    while toks and toks[0] in DETERMINERS:
        toks = toks[1:]
    if not toks:
        return n or "unknown"
    return " ".join(_stem(t) for t in toks)


def relation_key(rel: str) -> str:
    """Order-insensitive relation key, so 'personal_best_5k' and '5k_personal_best' match."""
    toks = [_stem(t) for t in re.findall(r"[a-z0-9]+", str(rel).lower()) if t not in RELATION_FILLER]
    return "_".join(sorted(dict.fromkeys(toks))) or "related_to"


def to_facts(raw: list[dict], session: Session) -> list[Fact]:
    turn_ids = {t.turn_id for t in session.turns}
    out = []
    for r in raw:
        subj, rel, obj = r.get("subject"), r.get("relation"), r.get("object")
        if not subj or not rel or obj in (None, ""):
            continue
        turn = str(r.get("turn", ""))
        if turn not in turn_ids:
            turn = next((t.turn_id for t in session.turns if t.role == "user"), session.turns[0].turn_id)
        subj_s = "user" if entity_key(subj) == "user" else str(subj).strip()
        obj_s = str(obj).strip()
        out.append(
            Fact(
                subject=entity_key(subj_s),
                relation=relation_key(rel),
                object=entity_key(obj_s),
                valid_from=norm_time(r.get("valid_from")) or session.date,
                recorded_at=session.date,
                source_turn=turn,
                exclusive=bool(r.get("exclusive")),
                valid_to=norm_time(r.get("valid_to")),
                subject_name=subj_s,
                object_name=obj_s,
            )
        )
    return out


def add_sessions_facts(store: Store, sessions: list[Session], raw: dict[str, list[dict]]) -> int:
    """Insert facts in the order the agent would have learned them (session date)."""
    n = 0
    for s in sorted(sessions, key=lambda s: s.date):
        for f in to_facts(raw.get(s.label, []), s):
            store.add_fact(f)
            n += 1
    return n
