import json
import re
from pathlib import Path

from backend.app.ingestion.pdf_loader import extract_pdf_pages


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def main(path: str = "evaluation/questions.json") -> None:
    questions = json.loads(Path(path).read_text(encoding="utf-8"))
    pdfs = {p.stem.lower(): p for p in Path("documents").rglob("*.pdf")}
    cache: dict[str, dict[int, str]] = {}
    problems = 0

    for q in questions:
        if not q.get("expected_source"):
            continue
        source = q["expected_source"].lower()
        stem = next((s for s in pdfs if source in s), None)
        if stem is None:
            print(f"NO PDF    {q['expected_source']} | {q['question']}")
            problems += 1
            continue
        if stem not in cache:
            cache[stem] = {
                p["page_number"]: normalize(p["text"]) for p in extract_pdf_pages(str(pdfs[stem]))
            }
        for page in q["expected_pages"]:
            text = cache[stem].get(page, "")
            if not any(anchor in text for anchor in q.get("anchors", [])):
                print(f"MISMATCH  page {page} | {q['question']}")
                problems += 1

    print("All expected pages verified." if problems == 0 else f"\n{problems} problem(s) to fix.")


if __name__ == "__main__":
    main()