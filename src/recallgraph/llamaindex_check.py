"""Cross-check the dense baseline against a stock LlamaIndex retriever (optional extra: `pip install -e ".[llamaindex]"`).

The dense arm in retrieve.py uses sqlite-vec. Here the same chunks and the same vectors go into a
LlamaIndex VectorStoreIndex (its default in-memory vector store), its retriever ranks them, and the
ranking is cut to the question's day and packed with the same packer. If the two agree, the baseline is the standard one and the
graph arm is not being compared with a weakened dense retriever.
"""

from __future__ import annotations

from .data import iter_questions, load_gold
from .embed import Embedder
from .ingest import chunk_sessions
from .memory import build_memory
from .metrics import all_gold_recall
from .retrieve import CANDIDATES, Retriever, day_end


def llamaindex_ranking(chunks, vectors, qvec, k: int = CANDIDATES) -> list[str]:
    from llama_index.core import VectorStoreIndex
    from llama_index.core.embeddings import MockEmbedding
    from llama_index.core.schema import QueryBundle, TextNode

    nodes = [TextNode(text=c.text, id_=c.chunk_id, embedding=[float(x) for x in v]) for c, v in zip(chunks, vectors)]
    # The embeddings are precomputed, so the embed model is never called; MockEmbedding only satisfies the API.
    index = VectorStoreIndex(nodes, embed_model=MockEmbedding(embed_dim=len(qvec)))
    hits = index.as_retriever(similarity_top_k=k).retrieve(QueryBundle(query_str="", embedding=[float(x) for x in qvec]))
    return [h.node.node_id for h in hits]


def crosscheck(questions_path, gold_path, qids: list[str], embedder: Embedder, budgets=(512, 1024, 2048), top=20) -> dict:
    gold = load_gold(gold_path)
    rows = []
    for q in iter_questions(questions_path, set(qids)):
        chunks = chunk_sessions(q.sessions)
        vecs = embedder.embed([c.text for c in chunks])
        store = build_memory(q.sessions, embedder)
        ours = Retriever(store, embedder.embed)
        qvec = embedder.embed([q.question])[0]
        ours_ids = [store.chunk(r).chunk_id for r in ours.dense(q.question, qvec)]
        li_ids = llamaindex_ranking(chunks, vecs, qvec)
        rowid = {store.chunk(r).chunk_id: r for r in range(1, len(chunks) + 1)}
        row = {"qid": q.qid, "top_overlap": len(set(ours_ids[:top]) & set(li_ids[:top])) / top, "same_order_top": ours_ids[:top] == li_ids[:top]}
        g = gold[q.qid]["turns"]
        if g:
            for b in budgets:
                packed_ours = ours.retrieve("dense", q.question, b, q.question_date).turn_ids
                li_rank = [rowid[c] for c in li_ids if store.chunk(rowid[c]).date <= day_end(q.question_date)]
                packed_li = ours.pack("dense", li_rank, [], b).turn_ids
                row[f"recall_ours_{b}"] = all_gold_recall(packed_ours, g)
                row[f"recall_llamaindex_{b}"] = all_gold_recall(packed_li, g)
        rows.append(row)
    scored = [r for r in rows if f"recall_ours_{budgets[0]}" in r]
    return {
        "n": len(rows),
        "mean_top_overlap": sum(r["top_overlap"] for r in rows) / len(rows),
        "same_order_top": sum(r["same_order_top"] for r in rows),
        "top": top,
        "recall_equal": {b: sum(r[f"recall_ours_{b}"] == r[f"recall_llamaindex_{b}"] for r in scored) for b in budgets},
        "n_scored": len(scored),
        "rows": rows,
    }
