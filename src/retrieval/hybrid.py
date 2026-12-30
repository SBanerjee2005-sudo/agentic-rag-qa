import json
import pickle
import re
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointStruct,
    VectorParams,
)
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNKS_PATH = Path("data/parsed/chunks.jsonl")
QDRANT_PATH = Path("data/qdrant_db")
COLLECTION_NAME = "nvidia_docs"
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_DIM = 384
BM25_PATH = Path("data/parsed/bm25_index.pkl")


def tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words for BM25."""
    return re.findall(r"\w+", text.lower())


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict[str, Any]]:
    """Load chunk records from chunks.jsonl."""
    chunks: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


class HybridRetriever:
    """Hybrid dense (Qdrant + BGE) and sparse (BM25) retriever with RRF fusion."""

    def __init__(
        self,
        chunks_path: Path = CHUNKS_PATH,
        qdrant_path: Path = QDRANT_PATH,
        collection_name: str = COLLECTION_NAME,
        bm25_path: Path = BM25_PATH,
        model_name: str = EMBED_MODEL_NAME,
    ) -> None:
        self.chunks_path = chunks_path
        self.qdrant_path = qdrant_path
        self.collection_name = collection_name
        self.bm25_path = bm25_path
        self.model_name = model_name

        self.qdrant_path.mkdir(parents=True, exist_ok=True)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        self.chunks_path.parent.mkdir(parents=True, exist_ok=True)
        self.client = QdrantClient(path=str(self.qdrant_path))
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
        self._model: SentenceTransformer | None = None
        self._bm25: BM25Okapi | None = None
        self._chunks: list[dict[str, Any]] | None = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy-load the SentenceTransformer embedding model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def build_index(self, force: bool = False) -> None:
        """Build local Qdrant dense index and BM25 sparse index from chunks.jsonl."""
        chunks = load_chunks(self.chunks_path)
        total_chunks = len(chunks)

        # 1. Dense Index (Qdrant)
        skip_qdrant = False
        if not force and self.client.collection_exists(self.collection_name):
            existing_count = self.client.count(
                collection_name=self.collection_name,
                exact=True,
            ).count
            if existing_count == total_chunks:
                print(
                    f"Skipping Qdrant indexing ({self.collection_name} already has "
                    f"{existing_count} points)."
                )
                skip_qdrant = True

        if not skip_qdrant:
            if self.client.collection_exists(self.collection_name):
                self.client.delete_collection(self.collection_name)
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
            texts = [c["text"] for c in chunks]
            print(f"Encoding {total_chunks} chunks with {self.model_name}...")
            embeddings = self.model.encode(
                texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["chunk_id"])),
                    vector=embeddings[idx].tolist(),
                    payload=chunk,
                )
                for idx, chunk in enumerate(chunks)
            ]
            batch_size = 100
            for start in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                )
            print(f"Indexed {total_chunks} points into Qdrant ({self.collection_name}).")

        # 2. Sparse Index (BM25)
        skip_bm25 = False
        if not force and self.bm25_path.exists():
            with self.bm25_path.open("rb") as f:
                saved = pickle.load(f)
            if len(saved.get("chunks", [])) == total_chunks:
                self._bm25 = saved["bm25"]
                self._chunks = saved["chunks"]
                print(f"Skipping BM25 indexing ({self.bm25_path} already has {total_chunks} chunks).")
                skip_bm25 = True

        if not skip_bm25:
            tokenized_corpus = [tokenize(c["text"]) for c in chunks]
            bm25 = BM25Okapi(tokenized_corpus)
            self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
            with self.bm25_path.open("wb") as f:
                pickle.dump({"bm25": bm25, "chunks": chunks}, f)
            self._bm25 = bm25
            self._chunks = chunks
            print(f"Saved BM25 index for {total_chunks} chunks to {self.bm25_path}.")

    def _ensure_bm25_loaded(self) -> None:
        """Load the BM25 index from disk if available, or initialize empty state."""
        if self._bm25 is not None and self._chunks is not None:
            return
        if self.bm25_path.exists():
            with self.bm25_path.open("rb") as f:
                saved = pickle.load(f)
            self._bm25 = saved["bm25"]
            self._chunks = saved["chunks"]
        elif self.chunks_path.exists():
            chunks = load_chunks(self.chunks_path)
            self._chunks = chunks
            if chunks:
                self._bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])
            else:
                self._bm25 = None
        else:
            self._chunks = []
            self._bm25 = None

    def list_documents(self) -> list[dict[str, Any]]:
        """Return summary metadata (filename, chunk_count, page_count) for indexed documents."""
        self._ensure_bm25_loaded()
        chunks = self._chunks or []

        by_file: dict[str, dict[str, Any]] = {}
        for chunk in chunks:
            fname = chunk.get("filename", "unknown")
            entry = by_file.setdefault(fname, {"chunk_count": 0, "pages": set()})
            entry["chunk_count"] += 1
            if "page_number" in chunk:
                entry["pages"].add(chunk["page_number"])

        return [
            {
                "filename": fname,
                "chunk_count": info["chunk_count"],
                "page_count": len(info["pages"]),
            }
            for fname, info in sorted(by_file.items())
        ]

    def upsert_chunks(
        self,
        new_chunks: list[dict[str, Any]],
        replace_filename: str | None = None,
    ) -> int:
        """Embed and upsert new chunks into Qdrant and rebuild the BM25 index."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )

        if replace_filename:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="filename",
                                match=MatchValue(value=replace_filename),
                            )
                        ]
                    )
                ),
            )

        if new_chunks:
            texts = [c["text"] for c in new_chunks]
            embeddings = self.model.encode(
                texts,
                batch_size=64,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            points = [
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk["chunk_id"])),
                    vector=embeddings[idx].tolist(),
                    payload=chunk,
                )
                for idx, chunk in enumerate(new_chunks)
            ]
            batch_size = 100
            for start in range(0, len(points), batch_size):
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points[start : start + batch_size],
                )

        # Update in-memory chunks and rebuild BM25 index.
        existing_chunks: list[dict[str, Any]] = []
        if self._chunks is not None:
            existing_chunks = list(self._chunks)
        elif self.bm25_path.exists():
            self._ensure_bm25_loaded()
            existing_chunks = list(self._chunks or [])
        elif self.chunks_path.exists():
            existing_chunks = load_chunks(self.chunks_path)

        new_ids = {c["chunk_id"] for c in new_chunks}
        filtered_existing = [
            c
            for c in existing_chunks
            if (not replace_filename or c.get("filename") != replace_filename)
            and c.get("chunk_id") not in new_ids
        ]
        updated_chunks = filtered_existing + list(new_chunks)

        tokenized_corpus = [tokenize(c["text"]) for c in updated_chunks]
        bm25 = BM25Okapi(tokenized_corpus)
        self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
        with self.bm25_path.open("wb") as f:
            pickle.dump({"bm25": bm25, "chunks": updated_chunks}, f)

        self._bm25 = bm25
        self._chunks = updated_chunks
        return len(new_chunks)

    def search_dense(
        self,
        query: str,
        top_k: int = 25,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search Qdrant using normalized BGE query embeddings."""
        if not self.client.collection_exists(self.collection_name):
            return []
        if self.client.count(collection_name=self.collection_name, exact=False).count == 0:
            return []
        query_vec = self.model.encode(query, normalize_embeddings=True).tolist()
        query_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="filename",
                        match=MatchValue(value=filename_filter),
                    )
                ]
            )
            if filename_filter
            else None
        )
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            query_filter=query_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["dense_score"] = float(point.score)
            results.append(payload)
        return results

    def search_bm25(
        self,
        query: str,
        top_k: int = 25,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search the BM25 index using lowercase regex tokenization."""
        self._ensure_bm25_loaded()
        if self._bm25 is None or not self._chunks:
            return []

        tokens = tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk = self._chunks[int(idx)]
            if filename_filter and chunk.get("filename") != filename_filter:
                continue
            item = dict(chunk)
            item["bm25_score"] = score
            results.append(item)
            if len(results) >= top_k:
                break
        return results

    def search_hybrid(
        self,
        query: str,
        top_k: int = 10,
        candidate_k: int = 25,
        rrf_k: int = 60,
        filename_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fuse dense and BM25 rankings using Reciprocal Rank Fusion."""
        dense_results = self.search_dense(
            query, top_k=candidate_k, filename_filter=filename_filter
        )
        bm25_results = self.search_bm25(
            query, top_k=candidate_k, filename_filter=filename_filter
        )

        rrf_scores: dict[str, float] = defaultdict(float)
        dense_ranks: dict[str, int] = {}
        bm25_ranks: dict[str, int] = {}
        chunks_by_id: dict[str, dict[str, Any]] = {}

        for rank, item in enumerate(dense_results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
            dense_ranks[cid] = rank
            chunks_by_id[cid] = item

        for rank, item in enumerate(bm25_results, start=1):
            cid = item["chunk_id"]
            rrf_scores[cid] += 1.0 / (rrf_k + rank)
            bm25_ranks[cid] = rank
            if cid not in chunks_by_id:
                chunks_by_id[cid] = item

        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

        fused: list[dict[str, Any]] = []
        for cid in sorted_ids[:top_k]:
            chunk = chunks_by_id[cid]
            fused.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "filename": chunk["filename"],
                    "page_number": chunk["page_number"],
                    "section": chunk["section"],
                    "has_table": chunk["has_table"],
                    "text": chunk["text"],
                    "rrf_score": rrf_scores[cid],
                    "dense_rank": dense_ranks.get(cid),
                    "bm25_rank": bm25_ranks.get(cid),
                }
            )
        return fused


def main() -> None:
    retriever = HybridRetriever()
    retriever.build_index(force=False)

    queries = [
        "What was NVIDIA revenue and gross margin in fiscal year 2026?",
        "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        print("=" * 80)
        results = retriever.search_hybrid(query, top_k=10)[:3]
        for idx, res in enumerate(results, start=1):
            snippet = " ".join(res["text"].split())[:150]
            print(
                f"[{idx}] page={res['page_number']} | section={res['section']!r} | "
                f"rrf={res['rrf_score']:.5f} | dense_rank={res['dense_rank']} | "
                f"bm25_rank={res['bm25_rank']}"
            )
            print(f"    {snippet}")


if __name__ == "__main__":
    main()
