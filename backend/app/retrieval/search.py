import os
import re

from sqlalchemy import select, text

from backend.app.database import Document, DocumentChunk, SessionLocal
from backend.app.retrieval.embeddings import generate_embedding

RRF_K = 60        # standard Reciprocal Rank Fusion constant
CANDIDATES = 30   # how many candidates each method contributes before fusion
DEFAULT_MODE = os.getenv("SEARCH_MODE", "vector")  # vector | hybrid | rerank | hybrid_rerank
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
PER_DOC_MIN = int(os.getenv("PER_DOC_MIN", "2"))   # slots guaranteed per document in comparisons

# Words that signal a comparison between technologies (and so, usually, between documents).
COMPARISON_PATTERN = re.compile(
    r"\b(difference|differences|differ|differs|compare|compared|comparison|versus|vs|contrast)\b",
    re.IGNORECASE,
)

_reranker = None

KEYWORD_SQL = text(
    """
    SELECT c.id AS chunk_id, d.title AS title, c.page_number AS page,
           c.chunk_index AS chunk_index, c.content AS content
    FROM document_chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE c.tsv @@ to_tsquery('english', :query)
    ORDER BY ts_rank_cd(c.tsv, to_tsquery('english', :query), CAST(:norm AS integer)) DESC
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


def vector_search(query_vector: list[float], limit: int, document_id: int | None = None) -> list[dict]:
    distance = DocumentChunk.embedding.cosine_distance(query_vector)
    stmt = (
        select(DocumentChunk, Document.title, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(distance)
        .limit(limit)
    )
    if document_id is not None:
        stmt = stmt.where(DocumentChunk.document_id == document_id)
    with SessionLocal() as session:
        rows = session.execute(stmt).all()
    return [
        _item(c.id, title, c.page_number, c.chunk_index, c.content, round(1 - dist, 3))
        for c, title, dist in rows
    ]


def document_ids() -> list[int]:
    with SessionLocal() as session:
        return list(session.execute(select(Document.id).order_by(Document.id)).scalars())


def is_comparison(question: str) -> bool:
    return bool(COMPARISON_PATTERN.search(question))


def build_tsquery(question: str) -> str:
    """Turn a question into an OR query of its meaningful terms (letters and digits only)."""
    terms = [t for t in re.findall(r"[A-Za-z0-9]+", question.lower()) if len(t) > 1]
    return " | ".join(dict.fromkeys(terms))  # de-duplicated, order kept


def keyword_search(question: str, limit: int, rank_norm: int = 0) -> list[dict]:
    query = build_tsquery(question)
    if not query:
        return []
    with SessionLocal() as session:
        rows = session.execute(
            KEYWORD_SQL, {"query": query, "limit": limit, "norm": rank_norm}
        ).all()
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


def _fuse(vector_hits: list[dict], keyword_hits: list[dict], keyword_weight: float) -> list[dict]:
    """Weighted Reciprocal Rank Fusion of the two rankings."""
    fused: dict[int, dict] = {}
    for weight, ranking in ((1.0, vector_hits), (keyword_weight, keyword_hits)):
        for rank, item in enumerate(ranking, start=1):
            entry = fused.setdefault(item["chunk_id"], {**item, "rrf": 0.0})
            entry["rrf"] += weight / (RRF_K + rank)
    return sorted(fused.values(), key=lambda x: x["rrf"], reverse=True)


def rerank(question: str, candidates: list[dict], top_k: int) -> list[dict]:
    """Re-score candidates with a cross-encoder that reads question and passage together."""
    global _reranker
    if not candidates:
        return []
    if _reranker is None:
        from sentence_transformers import CrossEncoder

        _reranker = CrossEncoder(RERANK_MODEL, max_length=512)
    scores = _reranker.predict([(question, c["text"]) for c in candidates])
    ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)
    return [{**item, "rerank_score": round(float(score), 3)} for item, score in ranked[:top_k]]


def diverse_rerank(question: str, query_vector: list[float], top_k: int, pool: int) -> list[dict]:
    """
    For comparison questions: take candidates from EACH document, rerank them together,
    and guarantee every document at least PER_DOC_MIN of the final slots.
    """
    ids = document_ids()
    per_doc = max(10, pool // max(len(ids), 1))
    candidates: list[dict] = []
    for doc_id in ids:
        candidates.extend(vector_search(query_vector, per_doc, doc_id))

    ranked = rerank(question, candidates, len(candidates))

    by_document: dict[str, list[dict]] = {}
    for item in ranked:
        by_document.setdefault(item["document"], []).append(item)

    chosen: list[dict] = []
    for items in by_document.values():
        chosen.extend(items[:PER_DOC_MIN])
    chosen_ids = {c["chunk_id"] for c in chosen}
    for item in ranked:  # fill the remaining slots with the best of the rest
        if len(chosen) >= top_k:
            break
        if item["chunk_id"] not in chosen_ids:
            chosen.append(item)
            chosen_ids.add(item["chunk_id"])

    chosen.sort(key=lambda x: x["rerank_score"], reverse=True)
    return chosen[:max(top_k, PER_DOC_MIN * len(by_document))]


def search_chunks(
    question: str,
    top_k: int = 5,
    mode: str | None = None,
    keyword_weight: float = 1.0,
    rank_norm: int = 0,
    pool: int = 30,
) -> list[dict]:
    """
    mode:
      'vector'        semantic search only
      'hybrid'        semantic + keyword, fused with weighted RRF
      'rerank'        semantic top `pool`, then cross-encoder reranking
                      (comparison questions: candidates from each document)
      'hybrid_rerank' hybrid top `pool`, then cross-encoder reranking
    """
    mode = mode or DEFAULT_MODE
    query_vector = generate_embedding(question)
    vector_hits = vector_search(query_vector, max(CANDIDATES, pool))

    if mode == "vector":
        return vector_hits[:top_k]

    if mode == "rerank":
        if is_comparison(question) and len(document_ids()) > 1:
            return diverse_rerank(question, query_vector, top_k, pool)
        return rerank(question, vector_hits[:pool], top_k)

    keyword_hits = keyword_search(question, CANDIDATES, rank_norm)
    fused = _fuse(vector_hits, keyword_hits, keyword_weight)

    if mode == "hybrid":
        ranked = fused[:top_k]
        _fill_missing_scores(ranked, query_vector)
        return ranked

    if mode == "hybrid_rerank":
        candidates = fused[:pool]
        _fill_missing_scores(candidates, query_vector)
        return rerank(question, candidates, top_k)

    raise ValueError(f"Unknown search mode: {mode}")


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    mode = sys.argv[2] if len(sys.argv) > 2 else None
    print(f"Question: {question} | mode: {mode or DEFAULT_MODE}")
    for r in search_chunks(question, mode=mode):
        print(f"\n[{r['score']}] {r['document']} | page {r['page']} | chunk {r['chunk_index']}")
        print(r["text"][:250])