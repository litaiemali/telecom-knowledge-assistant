import sys
from pathlib import Path

from backend.app.ingestion.pdf_loader import extract_pdf_pages


def find(term: str) -> None:
    pdfs = sorted(Path("documents").rglob("*.pdf"))
    for pdf in pdfs:
        hits = [p["page_number"] for p in extract_pdf_pages(str(pdf)) if term.lower() in p["text"].lower()]
        print(f"{pdf.name}: PDF pages {hits if hits else 'none'}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit('Usage: python -m evaluation.find_pages "search term"')
    find(" ".join(sys.argv[1:]))