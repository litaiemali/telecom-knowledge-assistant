import os

from dotenv import load_dotenv

load_dotenv()

PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").lower()
OPENAI_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
LOCAL_MODEL = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

_openai_client = None
_local_model = None


def _embed_openai(texts: list[str]) -> list[list[float]]:
    global _openai_client
    if _openai_client is None:
        from openai import OpenAI
        _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    vectors = []
    for start in range(0, len(texts), 100):  # send in batches of 100
        batch = texts[start:start + 100]
        response = _openai_client.embeddings.create(model=OPENAI_MODEL, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors


def _embed_local(texts: list[str]) -> list[list[float]]:
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer
        _local_model = SentenceTransformer(LOCAL_MODEL)
    return _local_model.encode(texts, normalize_embeddings=True).tolist()


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts (chunks or questions)."""
    if PROVIDER == "openai":
        return _embed_openai(texts)
    if PROVIDER == "local":
        return _embed_local(texts)
    raise ValueError(f"Unknown EMBEDDING_PROVIDER: {PROVIDER}")


def generate_embedding(text: str) -> list[float]:
    return generate_embeddings([text])[0]


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import numpy as np

    from backend.app.ingestion.chunker import chunk_pages
    from backend.app.ingestion.pdf_loader import extract_pdf_pages

    pdf_path = "documents/sample/telecom_manual.pdf"
    chunks = chunk_pages(extract_pdf_pages(pdf_path), document_name=Path(pdf_path).stem)

    vector = generate_embedding("GPON is a passive optical network technology.")
    print(f"Provider: {PROVIDER} | Vector dimensions: {len(vector)}")

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    chunk_vectors = np.array(generate_embeddings([c["text"] for c in chunks]))
    question_vector = np.array(generate_embedding(question))

    # Cosine similarity between the question and every chunk
    scores = chunk_vectors @ question_vector / (
        np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(question_vector)
    )

    print(f"\nQuestion: {question}\nTop 3 chunks:")
    for i in np.argsort(scores)[::-1][:3]:
        c = chunks[i]
        print(f"\n[{scores[i]:.3f}] page {c['page_number']}, chunk {c['chunk_index']}")
        print(c["text"][:300])