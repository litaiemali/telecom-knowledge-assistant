from sqlalchemy import select

from backend.app.agents.calculator import format_budget, optical_budget
from backend.app.database import Document, DocumentChunk, SessionLocal
from backend.app.retrieval.search import search_chunks

__all__ = ["optical_budget", "format_budget", "search_documents", "get_document_page"]


def search_documents(question: str, top_k: int = 5) -> list[dict]:
    """Search the knowledge base (semantic search + cross-encoder reranking)."""
    return search_chunks(question, top_k=top_k)


def get_document_page(document: str, page: int) -> dict:
    """Return the stored text of one page of a document (matched on part of its title)."""
    stmt = (
        select(Document.title, DocumentChunk.page_number, DocumentChunk.chunk_index, DocumentChunk.content)
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(Document.title.ilike(f"%{document}%"), DocumentChunk.page_number == page)
        .order_by(DocumentChunk.chunk_index)
    )
    with SessionLocal() as session:
        rows = session.execute(stmt).all()

    if not rows:
        return {"found": False, "document": document, "page": page, "text": ""}

    return {
        "found": True,
        "document": rows[0].title,
        "page": page,
        "text": "\n".join(r.content for r in rows),  # pages over ~700 tokens may repeat the chunk overlap
    }