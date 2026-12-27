import argparse
import json
from pathlib import Path
from typing import Any

import pymupdf4llm

RAW_DIR = Path("data/raw")
PARSED_DIR = Path("data/parsed")


def has_markdown_table(text: str) -> bool:
    """Return True if the Markdown text appears to contain a table."""
    return "|" in text


def parse_pdf(pdf_path: Path) -> list[dict[str, Any]]:
    """Parse a single PDF into a list of 1-based page dictionaries."""
    chunks = pymupdf4llm.to_markdown(str(pdf_path), page_chunks=True)
    doc_id = pdf_path.stem
    filename = pdf_path.name

    pages: list[dict[str, Any]] = []
    for page_number, chunk in enumerate(chunks, start=1):
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        pages.append(
            {
                "doc_id": doc_id,
                "filename": filename,
                "page_number": page_number,
                "text": text,
            }
        )
    return pages


def parse_all_pdfs(
    raw_dir: Path = RAW_DIR,
    parsed_dir: Path = PARSED_DIR,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Parse all PDFs in raw_dir and save <stem>_pages.json to parsed_dir."""
    parsed_dir.mkdir(parents=True, exist_ok=True)
    pdf_files = sorted(raw_dir.glob("*.pdf"))
    all_pages: list[dict[str, Any]] = []

    for pdf_path in pdf_files:
        out_path = parsed_dir / f"{pdf_path.stem}_pages.json"
        if out_path.exists() and not force:
            print(f"Skipping {pdf_path.name} (already exists at {out_path})")
            with out_path.open("r", encoding="utf-8") as f:
                pages = json.load(f)
            all_pages.extend(pages)
            continue

        print(f"Parsing {pdf_path.name}...")
        pages = parse_pdf(pdf_path)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(pages, f, ensure_ascii=False, indent=2)
        print(f"Saved {len(pages)} pages to {out_path}")
        all_pages.extend(pages)

    return all_pages


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse raw PDFs to page-level Markdown JSON.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-parse PDFs even if their parsed JSON already exists.",
    )
    args = parser.parse_args()

    pages = parse_all_pdfs(force=args.force)
    table_pages = [p for p in pages if has_markdown_table(p.get("text", ""))]

    print(f"\nTotal pages parsed: {len(pages)}")
    print(f"Pages containing Markdown tables (|): {len(table_pages)}")

    if table_pages:
        sample = table_pages[0]
        preview_lines = sample["text"].splitlines()[:20]
        print(
            f"\n20-line preview of {sample['filename']} "
            f"(page {sample['page_number']}):"
        )
        print("-" * 60)
        print("\n".join(preview_lines))
        print("-" * 60)
    else:
        print("\nNo pages containing Markdown tables were found.")


if __name__ == "__main__":
    main()
