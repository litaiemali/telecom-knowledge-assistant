from pathlib import Path

from backend.app.database import Document, DocumentChunk, SessionLocal, init_db
from backend.app.ingestion.chunker import chunk_pages
from backend.app.ingestion.pdf_loader import extract_pdf_pages
from backend.app.retrieval.embeddings import generate_embeddings


def ingest_pdf(pdf_path: str, title: str | None = None) -> dict:
    """Extract, chunk, embed and store one PDF. Skips duplicates by filename."""
    path = Path(pdf_path)
    title = title or path.stem
    init_db()

    with SessionLocal() as session:
        if session.query(Document).filter_by(filename=path.name).first():
            return {"status": "skipped", "reason": "already ingested", "filename": path.name}

        pages = extract_pdf_pages(str(path))
        chunks = chunk_pages(pages, document_name=title)
        if not chunks:
            return {"status": "empty", "reason": "no extractable text (scanned PDF?)", "filename": path.name}

        for chunk in chunks:
            chunk["text"] = chunk["text"].replace("\x00", "")  # PostgreSQL rejects NUL characters

        vectors = generate_embeddings([c["text"] for c in chunks])

        document = Document(filename=path.name, title=title)
        document.chunks = [
            DocumentChunk(
                content=c["text"],
                page_number=c["page_number"],
                chunk_index=c["chunk_index"],
                embedding=vector,
            )
            for c, vector in zip(chunks, vectors)
        ]
        session.add(document)
        session.commit()

        return {"status": "ingested", "filename": path.name, "pages": len(pages), "chunks": len(chunks)}


if __name__ == "__main__":
    import sys

    pdf = sys.argv[1] if len(sys.argv) > 1 else "documents/sample/telecom_manual.pdf"
    print(ingest_pdf(pdf))