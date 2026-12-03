"""Hybrid retrieval: vector search + Postgres full-text search, fused with RRF, then reranked."""
from functools import lru_cache

from app import llm
from app.config import CANDIDATES, RERANK_MODEL, TOP_K
from app.db import connect, to_pgvector
from app.fusion import reciprocal_rank_fusion

MODES = ("vector", "keyword", "hybrid", "hybrid_rerank")


def vector_search(conn, query: str, limit: int) -> list[int]:
    qvec = to_pgvector(llm.embed([query], llm.QUERY_PREFIX)[0])
    rows = conn.execute(
        "SELECT id FROM chunks ORDER BY embedding <=> %s::vector LIMIT %s", (qvec, limit)
    ).fetchall()
    return [r[0] for r in rows]


def keyword_search(conn, query: str, limit: int) -> list[int]:
    # OR the query terms: an AND query (the default) rarely matches a natural-language question.
    rows = conn.execute(
        """
        SELECT id FROM chunks,
            to_tsquery('english', replace(plainto_tsquery('english', %s)::text, '&', '|')) q
        WHERE tsv @@ q
        ORDER BY ts_rank_cd(tsv, q) DESC
        LIMIT %s
        """,
        (query, limit),
    ).fetchall()
    return [r[0] for r in rows]


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder  # heavy import; load once on first use

    return CrossEncoder(RERANK_MODEL)


def _fetch(conn, ids: list[int]) -> list[dict]:
    rows = conn.execute(
        """
        SELECT c.id, c.content, c.page, d.filename
        FROM chunks c JOIN documents d ON d.id = c.document_id
        WHERE c.id = ANY(%s)
        """,
        (ids,),
    ).fetchall()
    by_id = {r[0]: {"id": r[0], "content": r[1], "page": r[2], "filename": r[3]} for r in rows}
    return [by_id[i] for i in ids if i in by_id]


def search(query: str, mode: str = "hybrid") -> list[dict]:
    """Candidate chunks from vector, keyword or hybrid (RRF-fused) search."""
    with connect() as conn:
        if mode == "vector":
            ids = vector_search(conn, query, CANDIDATES)
        elif mode == "keyword":
            ids = keyword_search(conn, query, CANDIDATES)
        else:
            ids = reciprocal_rank_fusion(
                [vector_search(conn, query, CANDIDATES), keyword_search(conn, query, CANDIDATES)]
            )
        return _fetch(conn, ids[: CANDIDATES])


def rerank(query: str, chunks: list[dict]) -> list[dict]:
    if not chunks:
        return chunks
    scores = _reranker().predict([(query, c["content"]) for c in chunks])
    return [c for _, c in sorted(zip(scores, chunks), key=lambda p: p[0], reverse=True)]


def retrieve(query: str, mode: str = "hybrid_rerank", top_k: int = TOP_K) -> list[dict]:
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if mode == "hybrid_rerank":
        return rerank(query, search(query, "hybrid"))[:top_k]
    return search(query, mode)[:top_k]
