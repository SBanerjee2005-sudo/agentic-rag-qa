import json
from collections import Counter
from pathlib import Path

DATASET_PATH = Path("data/eval/golden_dataset.json")
CHUNKS_PATH = Path("data/parsed/chunks.jsonl")

REQUIRED_FIELDS = {
    "id",
    "question",
    "ground_truth",
    "expected_route",
    "question_type",
    "expected_keywords",
}
VALID_ROUTES = {"vectorstore", "web_search"}
EXPECTED_COUNTS = {
    "factual": 6,
    "table_lookup": 6,
    "multi_hop": 4,
    "unanswerable": 2,
    "web_search": 2,
}


def validate_dataset(
    dataset_path: Path = DATASET_PATH,
    chunks_path: Path = CHUNKS_PATH,
) -> None:
    """Validate structure, counts, and keyword presence for golden_dataset.json."""
    with dataset_path.open("r", encoding="utf-8") as f:
        items = json.load(f)

    assert isinstance(items, list) and len(items) == 20, (
        f"Expected 20 items, found {len(items)}"
    )

    chunks_text = ""
    if chunks_path.exists():
        chunks_text = "\n".join(
            json.loads(line)["text"]
            for line in chunks_path.open("r", encoding="utf-8")
            if line.strip()
        )

    seen_ids: set[str] = set()
    type_counts: Counter[str] = Counter()
    route_counts: Counter[str] = Counter()

    for idx, item in enumerate(items, start=1):
        missing = REQUIRED_FIELDS - set(item.keys())
        assert not missing, f"Item {idx} missing fields: {missing}"

        item_id = item["id"]
        assert item_id == f"q{idx:02d}", f"Expected id q{idx:02d}, got {item_id}"
        assert item_id not in seen_ids, f"Duplicate id: {item_id}"
        seen_ids.add(item_id)

        assert isinstance(item["question"], str) and item["question"].strip()
        assert isinstance(item["ground_truth"], str) and item["ground_truth"].strip()
        assert item["expected_route"] in VALID_ROUTES, (
            f"{item_id}: invalid expected_route {item['expected_route']!r}"
        )

        qtype = item["question_type"]
        assert qtype in EXPECTED_COUNTS, f"{item_id}: invalid question_type {qtype!r}"

        keywords = item["expected_keywords"]
        assert isinstance(keywords, list), f"{item_id}: expected_keywords must be a list"
        if qtype in {"unanswerable", "web_search"}:
            assert keywords == [], f"{item_id}: expected [] for {qtype}, got {keywords}"
        else:
            assert 2 <= len(keywords) <= 4, (
                f"{item_id}: expected 2-4 keywords for {qtype}, got {len(keywords)}"
            )
            if chunks_text:
                for kw in keywords:
                    assert kw in chunks_text, (
                        f"{item_id}: keyword {kw!r} not found in {chunks_path}"
                    )

        type_counts[qtype] += 1
        route_counts[item["expected_route"]] += 1

    assert dict(type_counts) == EXPECTED_COUNTS, (
        f"Question type count mismatch: {dict(type_counts)} != {EXPECTED_COUNTS}"
    )

    print(f"Validated {len(items)} items in {dataset_path}")
    print("Counts by question_type:")
    for qtype, count in EXPECTED_COUNTS.items():
        print(f"  - {qtype}: {type_counts[qtype]} (expected {count})")
    print("Counts by expected_route:")
    for route, count in sorted(route_counts.items()):
        print(f"  - {route}: {count}")
    print("All required fields, counts, and expected_keywords checks passed.")


if __name__ == "__main__":
    validate_dataset()
