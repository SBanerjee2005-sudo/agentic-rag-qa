import json
import pickle
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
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
        self.client = QdrantClient(path=str(self.qdrant_path))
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
                PointStruct(id=idx, vector=embeddings[idx].tolist(), payload=chunk)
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
        """Load the BM25 index from disk if not already in memory."""
        if self._bm25 is None or self._chunks is None:
            if not self.bm25_path.exists():
                raise FileNotFoundError(
                    f"BM25 index not found at {self.bm25_path}. Run build_index() first."
                )
            with self.bm25_path.open("rb") as f:
                saved = pickle.load(f)
            self._bm25 = saved["bm25"]
            self._chunks = saved["chunks"]

    def search_dense(self, query: str, top_k: int = 25) -> list[dict[str, Any]]:
        """Search Qdrant using normalized BGE query embeddings."""
        query_vec = self.model.encode(query, normalize_embeddings=True).tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vec,
            limit=top_k,
            with_payload=True,
        )
        results: list[dict[str, Any]] = []
        for point in response.points:
            payload = dict(point.payload or {})
            payload["dense_score"] = float(point.score)
            results.append(payload)
        return results

    def search_bm25(self, query: str, top_k: int = 25) -> list[dict[str, Any]]:
        """Search the BM25 index using lowercase regex tokenization."""
        self._ensure_bm25_loaded()
        assert self._bm25 is not None and self._chunks is not None

        tokens = tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked_indices = np.argsort(scores)[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            item = dict(self._chunks[int(idx)])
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
    ) -> list[dict[str, Any]]:
        """Fuse dense and BM25 rankings using Reciprocal Rank Fusion."""
        dense_results = self.search_dense(query, top_k=candidate_k)
        bm25_results = self.search_bm25(query, top_k=candidate_k)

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
