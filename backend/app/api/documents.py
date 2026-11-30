import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from sqlalchemy import func, select

from backend.app.database import Document, DocumentChunk, SessionLocal
from backend.app.ingestion.ingest import ingest_pdf

router = APIRouter(prefix="/documents", tags=["documents"])

UPLOAD_DIR = Path("documents/uploads")


@router.post("/upload")
def upload_document(file: UploadFile = File(...)):
    """Save a PDF, then extract, chunk, embed and store it."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported for now.")

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    destination = UPLOAD_DIR / Path(file.filename).name  # .name strips any folder components
    with destination.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    try:
        result = ingest_pdf(str(destination))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}")

    if result["status"] == "empty":
        raise HTTPException(status_code=422, detail=result["reason"])
    return result


@router.get("")
def list_documents():
    with SessionLocal() as session:
        rows = session.execute(
            select(Document, func.count(DocumentChunk.id))
            .outerjoin(DocumentChunk, DocumentChunk.document_id == Document.id)
            .group_by(Document.id)
            .order_by(Document.uploaded_at.desc())
        ).all()

    return [
        {
            "id": doc.id,
            "filename": doc.filename,
            "title": doc.title,
            "uploaded_at": doc.uploaded_at.isoformat(),
            "chunks": chunk_count,
        }
        for doc, chunk_count in rows
    ]


@router.delete("/{document_id}")
def delete_document(document_id: int):
    """Delete a document and all its chunks."""
    with SessionLocal() as session:
        document = session.get(Document, document_id)
        if document is None:
            raise HTTPException(status_code=404, detail="Document not found.")
        session.delete(document)
        session.commit()
    return {"status": "deleted", "id": document_id}