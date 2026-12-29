import json
from pathlib import Path
from typing import Any

from src.ingestion.chunker import OUTPUT_PATH as DEFAULT_CHUNKS_PATH
from src.ingestion.chunker import chunk_pages
from src.ingestion.parser import parse_pdf
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import _get_retriever


def ingest_single_pdf(
    pdf_path: Path,
    retriever: HybridRetriever | None = None,
    chunks_path: Path = DEFAULT_CHUNKS_PATH,
) -> dict[str, Any]:
    """Parse, chunk, persist, and incrementally index a single PDF file."""
    pdf_path = Path(pdf_path)
    pages = parse_pdf(pdf_path)
    new_chunks = chunk_pages(pages)

    existing_chunks: list[dict[str, Any]] = []
    if chunks_path.exists():
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if record.get("filename") != pdf_path.name:
                    existing_chunks.append(record)

    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_path.open("w", encoding="utf-8") as f:
        for chunk in existing_chunks + new_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    active_retriever = retriever if retriever is not None else _get_retriever()
    chunks_added = active_retriever.upsert_chunks(
        new_chunks,
        replace_filename=pdf_path.name,
    )

    return {
        "filename": pdf_path.name,
        "pages_parsed": len(pages),
        "chunks_added": chunks_added,
        "table_chunks": sum(1 for c in new_chunks if c.get("has_table")),
    }
