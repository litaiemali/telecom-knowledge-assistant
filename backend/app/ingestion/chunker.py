import re

import tiktoken

_encoding = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding.encode(text))


def clean_text(text: str) -> str:
    """Normalize whitespace without destroying paragraph breaks."""
    text = text.replace("\r", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 700, overlap: int = 100) -> list[str]:
    """Split text into windows of `chunk_size` tokens, overlapping by `overlap`."""
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    tokens = _encoding.encode(text)
    if len(tokens) <= chunk_size:
        return [text]

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start:start + chunk_size]
        chunks.append(_encoding.decode(window))
        if start + chunk_size >= len(tokens):
            break
    return chunks


def chunk_pages(
    pages: list[dict],
    document_name: str,
    chunk_size: int = 700,
    overlap: int = 100,
    min_tokens: int = 20,
) -> list[dict]:
    """Turn extracted pages into chunks that keep their source metadata."""
    chunks = []
    chunk_index = 0

    for page in pages:
        text = clean_text(page["text"])
        if count_tokens(text) < min_tokens:
            continue  # skip near-empty pages (blank, page number only)

        for piece in chunk_text(text, chunk_size, overlap):
            chunks.append({
                "text": piece,
                "document_name": document_name,
                "page_number": page["page_number"],
                "chunk_index": chunk_index,
            })
            chunk_index += 1

    return chunks


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from backend.app.ingestion.pdf_loader import extract_pdf_pages

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "documents/sample/telecom_manual.pdf"
    pages = extract_pdf_pages(pdf_path)
    chunks = chunk_pages(pages, document_name=Path(pdf_path).stem)

    sizes = [count_tokens(c["text"]) for c in chunks]
    print(f"Pages: {len(pages)} | Chunks: {len(chunks)}")
    print(f"Tokens per chunk: min={min(sizes)}, max={max(sizes)}, avg={sum(sizes) // len(sizes)}")

    for chunk in chunks[5:8]:
        print(f"\n--- chunk {chunk['chunk_index']} | {chunk['document_name']} | page {chunk['page_number']} ---")
        print(chunk["text"][:400])