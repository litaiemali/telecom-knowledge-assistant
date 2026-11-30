import pymupdf


def extract_pdf_pages(pdf_path: str) -> list[dict]:
    """Extract text page by page, keeping the page number."""
    document = pymupdf.open(pdf_path)
    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")
        if text.strip():
            pages.append({
                "page_number": page_number,
                "text": text,
            })

    document.close()
    return pages


if __name__ == "__main__":
    import sys

    pdf_path = sys.argv[1] if len(sys.argv) > 1 else "documents/sample/telecom_manual.pdf"
    pages = extract_pdf_pages(pdf_path)

    print(f"{len(pages)} pages with text extracted")
    for page in pages[:3]:
        print(f"\n--- PAGE {page['page_number']} ---")
        print(page["text"][:500])