from sqlalchemy import select

from backend.app.database import Document, DocumentChunk, SessionLocal
from backend.app.retrieval.embeddings import generate_embedding


def search_chunks(question: str, top_k: int = 5) -> list[dict]:
    """Return the top_k chunks closest in meaning to the question (cosine similarity)."""
    query_vector = generate_embedding(question)
    distance = DocumentChunk.embedding.cosine_distance(query_vector)

    stmt = (
        select(DocumentChunk, Document.title, distance.label("distance"))
        .join(Document, Document.id == DocumentChunk.document_id)
        .order_by(distance)
        .limit(top_k)
    )

    with SessionLocal() as session:
        rows = session.execute(stmt).all()

    return [
        {
            "document": title,
            "page": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "score": round(1 - dist, 3),
            "text": chunk.content,
        }
        for chunk, title, dist in rows
    ]


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    print(f"Question: {question}")
    for r in search_chunks(question):
        print(f"\n[{r['score']}] {r['document']} | page {r['page']} | chunk {r['chunk_index']}")
        print(r["text"][:250])