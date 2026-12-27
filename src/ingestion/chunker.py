import json
import re
from pathlib import Path
from typing import Any

import tiktoken

PARSED_DIR = Path("data/parsed")
OUTPUT_PATH = PARSED_DIR / "chunks.jsonl"

ENCODING = tiktoken.get_encoding("cl100k_base")

PROSE_TARGET_TOKENS = 500
PROSE_MAX_TOKENS = 550
PROSE_OVERLAP_TOKENS = 75
PROSE_MERGE_THRESHOLD = 80
PROSE_MIN_TOKENS = 30
TABLE_MAX_TOKENS = 650

HEADING_RE = re.compile(r"^\s*#{1,6}\s+(.+?)\s*$")
SEPARATOR_RE = re.compile(r"^\s*\|[\s:\-\|]+\|\s*$")
BOILERPLATE_STRIP_RE = re.compile(r"^[#*_`\s]+|[#*_`\s]+$")


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken cl100k_base."""
    return len(ENCODING.encode(text, disallowed_special=()))


def clean_heading(raw_heading: str) -> str:
    """Normalize a Markdown heading title by stripping emphasis and extra spaces."""
    cleaned = raw_heading.strip()
    while len(cleaned) >= 2 and (
        (cleaned.startswith("**") and cleaned.endswith("**"))
        or (cleaned.startswith("__") and cleaned.endswith("__"))
    ):
        cleaned = cleaned[2:-2].strip()
    cleaned = cleaned.strip("*_ ").strip()
    return cleaned


def is_table_line(line: str) -> bool:
    """Return True if the line is part of a Markdown table."""
    return line.lstrip().startswith("|")


def is_noise_line(line: str) -> bool:
    """Return True if a standalone non-table line is just a page number or Table of Contents boilerplate."""
    if is_table_line(line):
        return False
    stripped = BOILERPLATE_STRIP_RE.sub("", line.strip())
    if not stripped:
        return False
    return stripped.isdigit() or stripped.lower() == "table of contents"


def strip_noise_lines(text: str) -> str:
    """Remove standalone page-number and boilerplate lines while preserving table rows."""
    return "\n".join(line for line in text.splitlines() if not is_noise_line(line))


def split_blocks(text: str) -> list[tuple[str, str]]:
    """Split page Markdown into ('prose' | 'table', block_text) tuples."""
    blocks: list[tuple[str, str]] = []
    current_type: str | None = None
    current_lines: list[str] = []

    for line in text.splitlines():
        block_type = "table" if is_table_line(line) else "prose"
        if current_type is None:
            current_type = block_type
            current_lines.append(line)
        elif block_type == current_type:
            current_lines.append(line)
        else:
            block_text = "\n".join(current_lines).strip()
            if block_text:
                blocks.append((current_type, block_text))
            current_type = block_type
            current_lines = [line]

    if current_lines and current_type is not None:
        block_text = "\n".join(current_lines).strip()
        if block_text:
            blocks.append((current_type, block_text))

    return blocks


def split_table_block(table_text: str, max_tokens: int = TABLE_MAX_TOKENS) -> list[str]:
    """Keep a table intact unless it exceeds max_tokens, then split by rows with repeated header."""
    if count_tokens(table_text) <= max_tokens:
        return [table_text]

    lines = [line for line in table_text.splitlines() if line.strip()]
    if len(lines) <= 2:
        return [table_text]

    if SEPARATOR_RE.match(lines[1]) or "---" in lines[1]:
        header_lines = lines[:2]
        data_rows = lines[2:]
    else:
        header_lines = lines[:1]
        data_rows = lines[1:]

    if not data_rows:
        return [table_text]

    chunks: list[str] = []
    current_rows: list[str] = list(header_lines)

    for row in data_rows:
        candidate = "\n".join(current_rows + [row])
        if len(current_rows) > len(header_lines) and count_tokens(candidate) > max_tokens:
            chunks.append("\n".join(current_rows))
            current_rows = list(header_lines) + [row]
        else:
            current_rows.append(row)

    if len(current_rows) > len(header_lines):
        chunks.append("\n".join(current_rows))

    return chunks


def split_prose_block(
    prose_text: str,
    target_tokens: int = PROSE_TARGET_TOKENS,
    max_tokens: int = PROSE_MAX_TOKENS,
    overlap_tokens: int = PROSE_OVERLAP_TOKENS,
) -> list[str]:
    """Split a prose block into ~450-550 token chunks with ~75 tokens of overlap."""
    if count_tokens(prose_text) <= max_tokens:
        return [prose_text]

    units = re.findall(r"\S+\s*", prose_text)
    if not units:
        return []

    unit_tokens = [count_tokens(u) for u in units]
    chunks: list[str] = []
    start = 0
    n = len(units)

    while start < n:
        end = start
        total = 0
        while end < n:
            next_tok = unit_tokens[end]
            if end > start and total + next_tok > target_tokens:
                # Allow growing up to max_tokens if we haven't reached target yet, otherwise stop.
                break
            if end > start and total + next_tok > max_tokens:
                break
            total += next_tok
            end += 1

        if end == start:
            end = start + 1

        chunk_text = "".join(units[start:end]).strip()
        if chunk_text:
            chunks.append(chunk_text)

        if end >= n:
            break

        # Walk back from `end` to build ~overlap_tokens of overlap.
        overlap_acc = 0
        next_start = end
        while next_start > start + 1 and overlap_acc < overlap_tokens:
            next_start -= 1
            overlap_acc += unit_tokens[next_start]

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def merge_and_filter_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge consecutive small prose chunks on the same page/section and drop tiny non-table chunks."""
    merged: list[dict[str, Any]] = []
    for chunk in chunks:
        if (
            merged
            and not merged[-1]["has_table"]
            and not chunk["has_table"]
            and merged[-1]["doc_id"] == chunk["doc_id"]
            and merged[-1]["page_number"] == chunk["page_number"]
            and merged[-1]["section"] == chunk["section"]
            and (
                merged[-1]["token_count"] < PROSE_MERGE_THRESHOLD
                or chunk["token_count"] < PROSE_MERGE_THRESHOLD
            )
        ):
            combined_text = f"{merged[-1]['text']}\n\n{chunk['text']}".strip()
            combined_tokens = count_tokens(combined_text)
            if combined_tokens < PROSE_MAX_TOKENS:
                merged[-1]["text"] = combined_text
                merged[-1]["token_count"] = combined_tokens
                continue
        merged.append(chunk)

    filtered = [c for c in merged if c["has_table"] or c["token_count"] >= PROSE_MIN_TOKENS]

    page_counters: dict[tuple[str, int], int] = {}
    for chunk in filtered:
        key = (chunk["doc_id"], chunk["page_number"])
        page_counters[key] = page_counters.get(key, 0) + 1
        chunk["chunk_id"] = f"{chunk['doc_id']}_p{chunk['page_number']:04d}_c{page_counters[key]:03d}"

    return filtered


def chunk_pages(pages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a document's ordered pages into table-safe chunks with section tracking."""
    chunks: list[dict[str, Any]] = []
    current_section = "General"

    for page in pages:
        doc_id = page["doc_id"]
        filename = page["filename"]
        page_number = page["page_number"]
        text = strip_noise_lines(page.get("text", ""))

        blocks = split_blocks(text)
        page_chunk_idx = 0

        for block_type, block_text in blocks:
            if block_type == "table":
                table_parts = split_table_block(block_text)
                for part in table_parts:
                    page_chunk_idx += 1
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}_p{page_number:04d}_c{page_chunk_idx:03d}",
                            "doc_id": doc_id,
                            "filename": filename,
                            "page_number": page_number,
                            "section": current_section,
                            "has_table": True,
                            "token_count": count_tokens(part),
                            "text": part,
                        }
                    )
            else:
                # Split prose at heading boundaries so each chunk gets its accurate section.
                sub_lines: list[str] = []
                sub_section = current_section

                for line in block_text.splitlines():
                    match = HEADING_RE.match(line)
                    if match:
                        pending_text = "\n".join(sub_lines).strip()
                        if pending_text:
                            for part in split_prose_block(pending_text):
                                page_chunk_idx += 1
                                chunks.append(
                                    {
                                        "chunk_id": f"{doc_id}_p{page_number:04d}_c{page_chunk_idx:03d}",
                                        "doc_id": doc_id,
                                        "filename": filename,
                                        "page_number": page_number,
                                        "section": sub_section,
                                        "has_table": False,
                                        "token_count": count_tokens(part),
                                        "text": part,
                                    }
                                )
                            sub_lines = []

                        title = clean_heading(match.group(1))
                        if title:
                            current_section = title
                        sub_section = current_section
                        sub_lines.append(line)
                    else:
                        sub_lines.append(line)

                remaining_text = "\n".join(sub_lines).strip()
                if remaining_text:
                    for part in split_prose_block(remaining_text):
                        page_chunk_idx += 1
                        chunks.append(
                            {
                                "chunk_id": f"{doc_id}_p{page_number:04d}_c{page_chunk_idx:03d}",
                                "doc_id": doc_id,
                                "filename": filename,
                                "page_number": page_number,
                                "section": sub_section,
                                "has_table": False,
                                "token_count": count_tokens(part),
                                "text": part,
                            }
                        )

    return merge_and_filter_chunks(chunks)


def build_chunks(
    parsed_dir: Path = PARSED_DIR,
    output_path: Path = OUTPUT_PATH,
) -> list[dict[str, Any]]:
    """Read all *_pages.json files in parsed_dir and write chunks.jsonl."""
    page_files = sorted(parsed_dir.glob("*_pages.json"))
    all_chunks: list[dict[str, Any]] = []

    for page_file in page_files:
        with page_file.open("r", encoding="utf-8") as f:
            pages = json.load(f)
        doc_chunks = chunk_pages(pages)
        all_chunks.extend(doc_chunks)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for chunk in all_chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

    return all_chunks


def main() -> None:
    chunks = build_chunks()
    total = len(chunks)
    if total == 0:
        print("No chunks created (no *_pages.json files or empty content).")
        return

    token_counts = [c["token_count"] for c in chunks]
    table_chunks = [c for c in chunks if c["has_table"]]

    avg_tokens = sum(token_counts) / total
    min_tokens = min(token_counts)
    max_tokens = max(token_counts)

    print(f"Total chunks created: {total}")
    print(f"Token count - avg: {avg_tokens:.1f}, min: {min_tokens}, max: {max_tokens}")
    print(f"Chunks with has_table=True: {len(table_chunks)}")

    if table_chunks:
        sample = table_chunks[0]
        print(
            f"\nPreview of table chunk ({sample['chunk_id']}, "
            f"section={sample['section']!r}, tokens={sample['token_count']}):"
        )
        print("-" * 60)
        print("\n".join(sample["text"].splitlines()[:20]))
        print("-" * 60)


if __name__ == "__main__":
    main()
