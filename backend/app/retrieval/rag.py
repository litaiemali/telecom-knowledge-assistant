import os
import re

from dotenv import load_dotenv

from backend.app.retrieval.search import search_chunks

load_dotenv()

PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()  # "openai" (any OpenAI-compatible API) or "anthropic"
MODEL = os.getenv("LLM_MODEL")
API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL") or None
TOP_K = int(os.getenv("TOP_K", "5"))
MIN_SCORE = float(os.getenv("MIN_SCORE", "0.2"))

NOT_FOUND = "I could not find enough information in the uploaded documents to answer this question."

SYSTEM_PROMPT = f"""You are a telecommunications technical assistant.

Answer using ONLY the numbered context passages provided by the user. Ignore anything you know from general knowledge.

Rules:
1. Do not invent technical information, numbers or deployment claims.
2. If the context does not contain the answer, reply exactly: "{NOT_FOUND}"
3. Every sentence that states a technical fact must end with a citation such as [1] or [2][3]. If you cannot cite it, do not write it.
4. Distinguish facts stated in the context from explanations or assumptions, and label assumptions clearly.
5. When comparing two technologies, describe a side only if the passages describe it. If the passages do not cover one side, say that it was not found in the retrieved passages. Never claim that something is absent from the documents themselves, because you only see a few passages.
6. If passages contradict each other, explain the contradiction.
7. Never cite a number that was not provided. Never invent a page number or source.
8. Be concise and precise."""


def build_context(chunks: list[dict]) -> str:
    parts = []
    for number, chunk in enumerate(chunks, start=1):
        parts.append(f"[{number}] (document: {chunk['document']}, page {chunk['page']})\n{chunk['text']}")
    return "\n\n".join(parts)


def call_llm(system_prompt: str, user_prompt: str) -> str:
    if not MODEL:
        raise RuntimeError("LLM_MODEL is not set in .env")

    if PROVIDER == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=API_KEY)
        response = client.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        return response.content[0].text

    if PROVIDER == "openai":
        from openai import OpenAI

        client = OpenAI(api_key=API_KEY or "not-needed", base_url=BASE_URL)
        response = client.chat.completions.create(
            model=MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        return response.choices[0].message.content

    raise ValueError(f"Unknown LLM_PROVIDER: {PROVIDER}")


def answer_question(question: str, top_k: int = TOP_K) -> dict:
    """Retrieve chunks, ask the LLM, and attach sources from real metadata."""
    chunks = search_chunks(question, top_k=top_k)

    # Every result carries its cosine similarity, whatever the search mode:
    # refuse when even the best semantic match is weak.
    if not chunks or max(c["score"] for c in chunks) < MIN_SCORE:
        return {"answer": NOT_FOUND, "sources": [], "retrieved": chunks}

    user_prompt = f"Context:\n\n{build_context(chunks)}\n\nQuestion: {question}"
    answer = call_llm(SYSTEM_PROMPT, user_prompt)

    # Sources come from the metadata of passages we actually supplied, never from the model's text.
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(chunks)})
    sources, seen = [], set()
    for n in cited:
        chunk = chunks[n - 1]
        key = (chunk["document"], chunk["page"])
        if key not in seen:
            seen.add(key)
            sources.append({"document": chunk["document"], "page": chunk["page"], "chunk_index": chunk["chunk_index"]})

    return {"answer": answer, "sources": sources, "retrieved": chunks}


if __name__ == "__main__":
    import sys

    question = sys.argv[1] if len(sys.argv) > 1 else "What is the role of an OLT?"
    result = answer_question(question)

    print(f"\nQuestion: {question}\n")
    print(result["answer"])
    print("\nSources:")
    for s in result["sources"]:
        print(f"  - {s['document']}, page {s['page']} (chunk {s['chunk_index']})")
    if not result["sources"]:
        print("  (none)")