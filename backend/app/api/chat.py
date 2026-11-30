from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend.app.retrieval.rag import answer_question
from backend.app.retrieval.search import search_chunks

router = APIRouter(tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    top_k: int = Field(default=5, ge=1, le=20)


@router.post("/chat")
def chat(request: ChatRequest):
    """Answer a question using only the indexed documents, with citations."""
    try:
        return answer_question(request.question, top_k=request.top_k)
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Answer generation failed: {exc}")


@router.post("/search")
def search(request: ChatRequest):
    """Inspect the raw retrieved passages without calling the LLM."""
    return search_chunks(request.question, top_k=request.top_k)