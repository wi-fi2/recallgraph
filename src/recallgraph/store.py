"""One user's memory in one SQLite file: chunks, a fact graph with `supersedes` edges, BM25 and vectors.

Facts are bitemporal:

- valid time: `valid_from` / `valid_to`, when the fact was true in the world;
- transaction time: `recorded_at`, when the agent learned it (the session date).

A fact on an exclusive relation (one value at a time, like `lives_in`) is superseded by the next
fact on the same subject and relation with a different object. Supersession is an edge, not an
update, and the edge carries its own `recorded_at`, so "what did the agent believe on date K about
date V" has an answer: only edges and facts recorded by K count.

BM25 is SQLite FTS5; vectors are sqlite-vec (`vec0`, cosine distance).
"""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from .ingest import Chunk

SCHEMA = """
create table if not exists chunks (
    rowid integer primary key, chunk_id text unique, turn_id text, session text, role text,
    date text, text text, part int, parts int, tokens int);
create virtual table if not exists chunks_fts using fts5(text, content='chunks', content_rowid='rowid', tokenize='porter unicode61');
create table if not exists entities (id integer primary key, key text unique, name text);
create table if not exists facts (
    id integer primary key, subject int references entities(id), relation text, object int references entities(id),
    valid_from text, valid_to text, recorded_at text, source_turn text, exclusive int, text text);
create index if not exists facts_sr on facts(subject, relation);
create index if not exists facts_o on facts(object);
create table if not exists supersedes (
    new_id int references facts(id), old_id int references facts(id), at text, recorded_at text,
    primary key (new_id, old_id));
create virtual table if not exists facts_fts using fts5(text, content='facts', content_rowid='id', tokenize='porter unicode61');
create table if not exists meta (key text primary key, value text);
"""

STOPWORDS = set(
    "a an the and or but if of to in on at for with from by about as is are was were be been being do does did i me my "
    "mine we our you your he she it its they them their this that these those what which who whom when where why how "
    "can could would should will shall may might must have has had not no so than then there here up down out over "
    "into just also very more most some any all each few other such only own same too s t don now".split()
)


@dataclass
class Fact:
    subject: str
    relation: str
    object: str
    valid_from: str
    recorded_at: str
    source_turn: str
    exclusive: bool = False
    valid_to: str | None = None
    id: int | None = None
    subject_name: str | None = None
    object_name: str | None = None

    @property
    def text(self) -> str:
        return f"{self.subject_name or self.subject} {self.relation.replace('_', ' ')} {self.object_name or self.object}"


def norm_time(t: str | None) -> str | None:
    """'2023-05' / '2023-05-20' / '2023-05-20T10:30' -> 'YYYY-MM-DDTHH:MM' (comparable as strings)."""
    if not t:
        return None
    m = re.match(r"^(\d{4})(?:-(\d{1,2}))?(?:-(\d{1,2}))?(?:[T ](\d{2}):(\d{2}))?", str(t).strip())
    if not m:
        return None
    y, mo, d, hh, mm = m.groups()
    return f"{y}-{int(mo or 1):02d}-{int(d or 1):02d}T{hh or '00'}:{mm or '00'}"


def fts_query(text: str) -> str | None:
    terms = [w for w in re.findall(r"[A-Za-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]
    if not terms:
        return None
    return " OR ".join(f'"{w}"' for w in dict.fromkeys(terms))


def _vec(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


class Store:
    def __init__(self, path: str = ":memory:", dim: int = 384):
        import sqlite_vec

        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.enable_load_extension(True)
        sqlite_vec.load(self.db)
        self.db.enable_load_extension(False)
        self.dim = dim
        self.db.executescript(SCHEMA)
        self.db.execute(
            f"create virtual table if not exists chunks_vec using vec0(rowid integer primary key, embedding float[{dim}] distance_metric=cosine)"
        )
        self.db.execute(
            f"create virtual table if not exists facts_vec using vec0(id integer primary key, embedding float[{dim}] distance_metric=cosine)"
        )

    # ---- chunks -------------------------------------------------------------------------------
    def add_chunks(self, chunks: list[Chunk], vectors: np.ndarray | None = None) -> None:
        cur = self.db.cursor()
        for i, c in enumerate(chunks):
            cur.execute(
                "insert into chunks(chunk_id, turn_id, session, role, date, text, part, parts, tokens) values (?,?,?,?,?,?,?,?,?)",
                (c.chunk_id, c.turn_id, c.session, c.role, c.date, c.text, c.part, c.parts, c.tokens),
            )
            rowid = cur.lastrowid
            cur.execute("insert into chunks_fts(rowid, text) values (?, ?)", (rowid, c.text))
            if vectors is not None:
                cur.execute("insert into chunks_vec(rowid, embedding) values (?, ?)", (rowid, _vec(vectors[i])))
        self.db.commit()

    def chunk(self, rowid: int) -> Chunk:
        r = self.db.execute("select chunk_id, turn_id, session, role, date, text, part, parts from chunks where rowid = ?", (rowid,)).fetchone()
        return Chunk(*r)

    def chunk_tokens(self, rowid: int) -> int:
        return self.db.execute("select tokens from chunks where rowid = ?", (rowid,)).fetchone()[0]

    def chunks_of_turn(self, turn_id: str) -> list[int]:
        return [r[0] for r in self.db.execute("select rowid from chunks where turn_id = ? order by part", (turn_id,))]

    def user_chunks(self, rowids: list[int]) -> set[int]:
        if not rowids:
            return set()
        q = ",".join("?" * len(rowids))
        return {r[0] for r in self.db.execute(f"select rowid from chunks where role = 'user' and rowid in ({q})", rowids)}

    def all_chunks(self) -> list[Chunk]:
        return [Chunk(*r) for r in self.db.execute("select chunk_id, turn_id, session, role, date, text, part, parts from chunks order by rowid")]

    def dense_chunks(self, qvec: np.ndarray, k: int, max_date: str | None = None) -> list[tuple[int, float]]:
        """Top-k chunks by cosine similarity, among chunks dated by `max_date` (filtered before the cut)."""
        later = self.db.execute("select count(*) from chunks where date > ?", (max_date,)).fetchone()[0] if max_date else 0
        rows = self.db.execute(
            "select rowid, distance from chunks_vec where embedding match ? and k = ? order by distance", (_vec(qvec), k + later)
        ).fetchall()
        if later:
            ok = {r[0] for r in self.db.execute("select rowid from chunks where date <= ?", (max_date,))}
            rows = [r for r in rows if r[0] in ok]
        return [(r[0], 1.0 - r[1]) for r in rows[:k]]

    def bm25_chunks(self, query: str, k: int, max_date: str | None = None) -> list[tuple[int, float]]:
        q = fts_query(query)
        if not q:
            return []
        rows = self.db.execute(
            "select rowid, bm25(chunks_fts) from chunks_fts where chunks_fts match ? "
            "and rowid in (select rowid from chunks where date <= ?) order by bm25(chunks_fts) limit ?",
            (q, max_date or "9999-12-31T23:59", k),
        )
        return [(r[0], -r[1]) for r in rows]

    # ---- entities and facts -----------------------------------------------------------------------
    def entity(self, key: str, name: str | None = None) -> int:
        row = self.db.execute("select id from entities where key = ?", (key,)).fetchone()
        if row:
            return row[0]
        return self.db.execute("insert into entities(key, name) values (?, ?)", (key, name or key)).lastrowid

    def entity_name(self, eid: int) -> str:
        return self.db.execute("select name from entities where id = ?", (eid,)).fetchone()[0]

    def add_fact(self, f: Fact) -> int:
        """Insert a fact and link it into the supersession chain of its (subject, relation)."""
        s = self.entity(f.subject, f.subject_name)
        o = self.entity(f.object, f.object_name)
        vf, rec = norm_time(f.valid_from) or norm_time(f.recorded_at), norm_time(f.recorded_at)
        f.valid_from, f.recorded_at, f.valid_to = vf, rec, norm_time(f.valid_to)
        fid = self.db.execute(
            "insert into facts(subject, relation, object, valid_from, valid_to, recorded_at, source_turn, exclusive, text) "
            "values (?,?,?,?,?,?,?,?,?)",
            (s, f.relation, o, vf, f.valid_to, rec, f.source_turn, int(f.exclusive), f.text),
        ).lastrowid
        f.id = fid
        self.db.execute("insert into facts_fts(rowid, text) values (?, ?)", (fid, f.text))
        if f.exclusive:
            self._link_supersession(s, f.relation)
        self.db.commit()
        return fid

    def _link_supersession(self, s: int, rel: str) -> None:
        """Each fact on an exclusive (subject, relation) is superseded by the first later fact in valid
        time with a different object. Restating a value does not supersede, so after A, A, B both A
        facts end when B starts. Edges are only added, never removed: an edge records what the agent
        believed from its `recorded_at` on, and `valid_to` takes the earliest known end."""
        chain = self.db.execute(
            "select id, object, valid_from, recorded_at from facts where subject = ? and relation = ? and exclusive = 1 "
            "order by valid_from, recorded_at, id",
            (s, rel),
        ).fetchall()
        for i, (xid, xobj, _, xrec) in enumerate(chain):
            nxt = next((y for y in chain[i + 1 :] if y[1] != xobj), None)
            if nxt:
                self.db.execute("insert or ignore into supersedes values (?, ?, ?, ?)", (nxt[0], xid, nxt[2], max(xrec, nxt[3])))

    def index_facts(self, embed) -> None:
        """Embed every fact not yet in the vector table (embed: list[str] -> array)."""
        rows = self.db.execute("select id, text from facts where id not in (select id from facts_vec)").fetchall()
        if not rows:
            return
        vecs = embed([r[1] for r in rows])
        self.db.executemany("insert into facts_vec(id, embedding) values (?, ?)", [(r[0], _vec(v)) for r, v in zip(rows, vecs)])
        self.db.commit()

    def fact(self, fid: int) -> Fact:
        r = self.db.execute(
            "select f.id, es.key, f.relation, eo.key, f.valid_from, f.recorded_at, f.source_turn, f.exclusive, f.valid_to, es.name, eo.name "
            "from facts f join entities es on es.id = f.subject join entities eo on eo.id = f.object where f.id = ?",
            (fid,),
        ).fetchone()
        return Fact(r[1], r[2], r[3], r[4], r[5], r[6], bool(r[7]), r[8], r[0], r[9], r[10])

    def fact_ids(self) -> list[int]:
        return [r[0] for r in self.db.execute("select id from facts order by id")]

    def dense_facts(self, qvec: np.ndarray, k: int, known_at: str | None = None) -> list[tuple[int, float]]:
        """Top-k facts by cosine similarity, among facts recorded by `known_at` (filtered before the cut)."""
        if k <= 0 or not self.db.execute("select 1 from facts_vec limit 1").fetchone():
            return []
        later = self.db.execute("select count(*) from facts where recorded_at > ?", (known_at,)).fetchone()[0] if known_at else 0
        rows = self.db.execute(
            "select id, distance from facts_vec where embedding match ? and k = ? order by distance", (_vec(qvec), k + later)
        ).fetchall()
        if later:
            ok = {r[0] for r in self.db.execute("select id from facts where recorded_at <= ?", (known_at,))}
            rows = [r for r in rows if r[0] in ok]
        return [(r[0], 1.0 - r[1]) for r in rows[:k]]

    def bm25_facts(self, query: str, k: int, known_at: str | None = None) -> list[tuple[int, float]]:
        q = fts_query(query)
        if k <= 0 or not q:
            return []
        rows = self.db.execute(
            "select rowid, bm25(facts_fts) from facts_fts where facts_fts match ? "
            "and rowid in (select id from facts where recorded_at <= ?) order by bm25(facts_fts) limit ?",
            (q, known_at or "9999-12-31T23:59", k),
        )
        return [(r[0], -r[1]) for r in rows]

    def facts_of_turn(self, turn_id: str) -> list[int]:
        return [r[0] for r in self.db.execute("select id from facts where source_turn = ? order by id", (turn_id,))]

    def neighbours(self, fid: int, cap: int, qvec: np.ndarray | None = None, max_degree: int | None = None, known_at: str | None = None) -> list[int]:
        """Facts sharing an entity with fact `fid` (1 hop), at most `cap` per entity.

        Only facts recorded by `known_at` count, for the cap and for the degree alike. Entities with
        more than `max_degree` facts (hubs such as the user) are not expanded through. With qvec,
        neighbours are ranked by similarity to the query; otherwise newest first.
        """
        known = known_at or "9999-12-31T23:59"
        s, o = self.db.execute("select subject, object from facts where id = ?", (fid,)).fetchone()
        out: list[int] = []
        for e in dict.fromkeys((s, o)):
            ids = [
                r[0]
                for r in self.db.execute(
                    "select id from facts where (subject = ? or object = ?) and id != ? and recorded_at <= ? order by valid_from desc, id desc",
                    (e, e, fid, known),
                )
            ]
            if max_degree is not None and len(ids) + 1 > max_degree:  # degree counts fid itself
                continue
            if qvec is not None and ids:
                sims = self._fact_sims(ids, qvec)
                ids = [i for _, i in sorted(zip(sims, ids), key=lambda x: -x[0])]
            out.extend(i for i in ids[:cap] if i not in out)
        return out

    def _fact_sims(self, ids: list[int], qvec: np.ndarray) -> list[float]:
        q = ",".join("?" * len(ids))
        rows = dict(self.db.execute(f"select id, embedding from facts_vec where id in ({q})", ids).fetchall())
        return [float(np.frombuffer(rows[i], dtype=np.float32) @ qvec) if i in rows else -1.0 for i in ids]

    # ---- bitemporal queries ------------------------------------------------------------------------
    def valid_to(self, fid: int, known_at: str | None = None) -> str | None:
        """When fact `fid` stopped being true, as far as the agent knew at `known_at` (None: now)."""
        known_at = norm_time(known_at) or "9999-12-31T23:59"
        explicit = self.db.execute("select valid_to from facts where id = ?", (fid,)).fetchone()[0]
        edge = self.db.execute("select min(at) from supersedes where old_id = ? and recorded_at <= ?", (fid, known_at)).fetchone()[0]
        ends = [t for t in (explicit, edge) if t]
        return min(ends) if ends else None

    def superseded_by(self, fid: int, known_at: str | None = None) -> list[int]:
        known_at = norm_time(known_at) or "9999-12-31T23:59"
        return [r[0] for r in self.db.execute("select new_id from supersedes where old_id = ? and recorded_at <= ? order by at", (fid, known_at))]

    def latest(self, fid: int, known_at: str | None = None, valid_at: str | None = None) -> int:
        """Follow supersedes edges known by `known_at` to the newest fact in the chain that has started
        by `valid_at` (default: `known_at`). A successor the agent knows about but whose validity starts
        later (a planned move) is not promoted."""
        known = norm_time(known_at) or "9999-12-31T23:59"
        valid = norm_time(valid_at) or known
        seen = {fid}
        cur = fid
        while True:
            nxt = [
                r[0]
                for r in self.db.execute(
                    "select new_id from supersedes where old_id = ? and recorded_at <= ? and at <= ? order by at", (cur, known, valid)
                )
                if r[0] not in seen
            ]
            if not nxt:
                return cur
            cur = nxt[-1]
            seen.add(cur)

    def facts_as_of(self, valid_at: str, known_at: str | None = None) -> list[int]:
        """Facts true at `valid_at`, according to what the agent had recorded by `known_at`."""
        valid_at = norm_time(valid_at)
        known = norm_time(known_at) or "9999-12-31T23:59"
        rows = self.db.execute("select id from facts where recorded_at <= ? and valid_from <= ? order by id", (known, valid_at)).fetchall()
        out = []
        for (fid,) in rows:
            end = self.valid_to(fid, known)
            if end is None or end > valid_at:
                out.append(fid)
        return out

    def is_current(self, fid: int, at: str, known_at: str | None = None) -> bool:
        return fid in set(self.facts_as_of(at, known_at or at))

    def history(self, subject: str, relation: str, known_at: str | None = None) -> list[tuple[int, str, str | None]]:
        """(fact id, valid_from, valid_to) for a subject and relation, oldest first."""
        known = norm_time(known_at) or "9999-12-31T23:59"
        rows = self.db.execute(
            "select f.id, f.valid_from from facts f join entities e on e.id = f.subject where e.key = ? and f.relation = ? and f.recorded_at <= ? "
            "order by f.valid_from, f.recorded_at, f.id",
            (subject, relation, known),
        ).fetchall()
        return [(fid, vf, self.valid_to(fid, known)) for fid, vf in rows]

    def stats(self) -> dict:
        q = lambda sql: self.db.execute(sql).fetchone()[0]
        return {
            "chunks": q("select count(*) from chunks"),
            "entities": q("select count(*) from entities"),
            "facts": q("select count(*) from facts"),
            "supersedes": q("select count(*) from supersedes"),
        }
