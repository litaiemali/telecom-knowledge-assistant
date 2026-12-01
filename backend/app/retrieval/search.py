import re

from sqlalchemy import select, text

from backend.app.database import Document, DocumentChunk, SessionLocal
from backend.app.retrieval.embeddings import generate_embedding

RRF_K = 60        # standard Reciprocal Rank Fusion constant
CANDIDATES = 30   # how many candidates each method contributes before fusion

KEYWORD_SQL = text(
    """
    SELECT c.id AS chunk_id, d.title AS title, c.page_number AS page,
           c.chunk_index AS chunk_index, c.content AS content
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.tsv @@ to_tsquery('english', :query)
    ORDER BY ts_rank_cd(c.tsv, to_tsquery('english', :query)) DESC
    LIMIT :limit
    """
)


def _item(chunk_id, title, page, chunk_index, content, score):
    return {
        "chunk_id": chunk_id,
        "document": title,
        "page": page,
        "chunk_index": chunk_index,
        "score": score,  # cosine similarity (used by the "not found" gate)
        "text": content,
    }


def vector_search(query_vector: list[float], limit: int) -> list[dict]:
    distance = DocumentChunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(DocumentChunk, Document.title, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(distance)
        .limit(limit)
    )
    with SessionLocal() as session:
        rows = session.execute(stmt).all()
    return [
        _item(c.id, title, c.page_number, c.chunk_index, c.content, round(1 - dist, 3))
        for c, title, dist in rows
    ]


def build_tsquery(question: str) -> str:
    """Turn a question into an OR query of its meaningful terms (letters and digits only)."""
    terms = [t for t in re.findall(r"[A-Za-z0-9]+", question.lower()) if len(t) > 1]
    return " | ".join(dict.fromkeys(terms))  # de-duplicated, order kept


def keyword_search(question: str, limit: int) -> list[dict]:
    query = build_tsquery(question)
    if not query:
        return []
    with SessionLocal() as session:
        rows = session.execute(KEYWORD_SQL, {"query": query, "limit": limit}).all()
    return [_item(r.chunk_id, r.title, r.page, r.chunk_index, r.content, None) for r in rows]


def _fill_missing_scores(items: list[dict], query_vector: list[float]) -> None:
    """Keyword-only hits have no cosine score yet: compute it so every result has one."""
    missing = [i["chunk_id"] for i in items if i["score"] is None]
    if not missing:
        return
    distance = DocumentChunk.embedding.cosine_distance(query_vector)
    stmt = select(DocumentChunk.id, distance).where(DocumentChunk.id.in_(missing))
    with SessionLocal() as session:
        scores = {cid: round(1 - dist, 3) for cid, dist in session.execute(stmt)}
    for item in items:
        if item["score"] is None:
            item["score"] = scores.get(item["chunk_id"], 0.0)


def search_chunks(question: str, top_k: int = 5, mode: str = "hybrid") -> list[dict]:
    """mode: 'vector' (semantic only) or 'hybrid' (semantic + keyword, fused with RRF)."""
    query_vector = generate_embedding(question)
    vector_hits = vector_search(query_vector, CANDIDATES)
    if mode == "vector":
        return vector_hits[:top_k]

    keyword_hits = keyword_search(question, CANDIDATES)
    fused: dict[int, dict] = {}
    for ranking in (vector_hits, keyword_hits):
        for rank, item in enumerate(ranking, start=1):
            entry = fused.setdefault(item["chunk_id"], {**item, "rrf": 0.0})
            entry["rrf"] += 1.0 / (RRF_K + rank)

    ranked = sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)[:top_k]
    _fill_missing_scores(ranked, query_vector)
    return ranked


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    mode = sys.argv[2] if len(sys.argv) > 2 else "hybrid"
    print(f"Question: {question} | mode: {mode}")
    for r in search_chunks(question, mode=mode):
        print(f"\n[{r['score']}] {r['document']} | page {r['page']} | chunk {r['chunk_index']}")
        print(r["text"][:250])