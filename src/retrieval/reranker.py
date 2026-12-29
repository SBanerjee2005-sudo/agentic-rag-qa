import atexit
from typing import Any

import torch
from sentence_transformers import CrossEncoder

from src.retrieval.hybrid import HybridRetriever

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"


class CrossEncoderReranker:
    """Cross-encoder reranker with sigmoid-normalized relevance scores in [0.0, 1.0]."""

    def __init__(self, model_name: str = RERANK_MODEL_NAME) -> None:
        self.model_name = model_name
        self._model: CrossEncoder | None = None

    @property
    def model(self) -> CrossEncoder:
        """Lazy-load the CrossEncoder model."""
        if self._model is None:
            self._model = CrossEncoder(
                self.model_name,
                activation_fn=torch.nn.Sigmoid(),
            )
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Score (query, doc['text']) pairs, attach rerank_score, and return top_k."""
        if not candidates or top_k <= 0:
            return []

        pairs = [(query, doc["text"]) for doc in candidates]
        scores = self.model.predict(pairs)

        scored: list[dict[str, Any]] = []
        for doc, score in zip(candidates, scores):
            item = dict(doc)
            item["rerank_score"] = round(float(score), 4)
            scored.append(item)

        scored.sort(key=lambda d: d["rerank_score"], reverse=True)
        return scored[:top_k]


_default_retriever: HybridRetriever | None = None
_default_reranker: CrossEncoderReranker | None = None


def _get_retriever() -> HybridRetriever:
    global _default_retriever
    if _default_retriever is None:
        _default_retriever = HybridRetriever()
    return _default_retriever


def _get_reranker() -> CrossEncoderReranker:
    global _default_reranker
    if _default_reranker is None:
        _default_reranker = CrossEncoderReranker()
    return _default_reranker


def close_retriever() -> None:
    """Close the shared Qdrant client cleanly on exit."""
    global _default_retriever
    if _default_retriever is not None:
        try:
            _default_retriever.client.close()
        except Exception:
            pass
        _default_retriever = None


atexit.register(close_retriever)


def retrieve_and_rerank(
    query: str,
    top_k: int = 5,
    candidate_k: int = 25,
    filename_filter: str | None = None,
) -> list[dict[str, Any]]:
    """Run hybrid retrieval (top candidate_k) followed by cross-encoder reranking (top_k)."""
    retriever = _get_retriever()
    reranker = _get_reranker()
    candidates = retriever.search_hybrid(
        query,
        top_k=candidate_k,
        filename_filter=filename_filter,
    )
    return reranker.rerank(query, candidates, top_k=top_k)


def main() -> None:
    queries = [
        "What was NVIDIA revenue and gross margin in fiscal year 2026?",
        "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
        "What was NVIDIA CEO Jen-Hsun Huang total compensation in fiscal year 2026?",
    ]

    for query in queries:
        print(f"\nQuery: {query}")
        print("=" * 80)
        results = retrieve_and_rerank(query, top_k=5, candidate_k=25)[:3]
        for idx, res in enumerate(results, start=1):
            snippet = " ".join(res["text"].split())[:150]
            print(
                f"[{idx}] page={res['page_number']} | section={res['section']!r} | "
                f"rrf_score={res['rrf_score']:.5f} | rerank_score={res['rerank_score']:.4f}"
            )
            print(f"    {snippet}")


if __name__ == "__main__":
    main()
