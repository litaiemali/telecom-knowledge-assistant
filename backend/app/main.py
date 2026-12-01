from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.app.api import chat, documents
from backend.app.database import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    # Load the embedding model and the reranker at startup so the first question isn't slow.
    from backend.app.retrieval.search import search_chunks

    search_chunks("warm-up", top_k=1)
    yield


app = FastAPI(title="Telecom Knowledge Assistant", lifespan=lifespan)
app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
def health():
    return {"status": "ok"}