from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client
from pydantic import BaseModel, Field

import src.config  # noqa: F401 - ensures .env is loaded
from src.agent.graph import run_agent
from src.agent.nodes import GEMINI_MODEL
from src.retrieval.hybrid import COLLECTION_NAME, EMBED_MODEL_NAME
from src.retrieval.reranker import (
    RERANK_MODEL_NAME,
    _get_reranker,
    _get_retriever,
    close_retriever,
)

BENCHMARK_SUMMARY_PATH = Path("data/eval/ablation_summary.md")


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer.")


class RelevantDocSummary(BaseModel):
    filename: str
    page_number: int
    section: str
    rerank_score: float | None = None
    snippet: str


class TraceEntryModel(BaseModel):
    node: str
    decision: str
    latency_ms: float


class QueryResponse(BaseModel):
    answer: str
    route: str
    citations: list[str]
    is_grounded: bool
    retry_count: int
    relevant_docs: list[RelevantDocSummary]
    trace_log: list[TraceEntryModel]


class HealthResponse(BaseModel):
    status: str
    indexed_chunks: int
    llm_model: str
    embedding_model: str
    reranker_model: str


class BenchmarkResponse(BaseModel):
    markdown: str


def warmup_resources() -> None:
    """Warm up Qdrant client, BM25 index, and reranker instance."""
    retriever = _get_retriever()
    retriever._ensure_bm25_loaded()
    _get_reranker()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Manage startup warmup and clean shutdown of Qdrant and Langfuse."""
    warmup_resources()
    try:
        yield
    finally:
        try:
            get_client().flush()
        except Exception:
            pass
        close_retriever()


app = FastAPI(
    title="NVIDIA Agentic RAG API",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return service health, indexed chunk count, and active model info."""
    retriever = _get_retriever()
    count = 0
    if retriever.client.collection_exists(COLLECTION_NAME):
        count = retriever.client.count(collection_name=COLLECTION_NAME, exact=True).count
    return HealthResponse(
        status="ok",
        indexed_chunks=count,
        llm_model=GEMINI_MODEL,
        embedding_model=EMBED_MODEL_NAME,
        reranker_model=RERANK_MODEL_NAME,
    )


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(payload: QueryRequest) -> QueryResponse:
    """Run the Agentic RAG workflow in a threadpool and return structured results."""
    state = await run_in_threadpool(run_agent, payload.question)

    relevant_docs = [
        RelevantDocSummary(
            filename=doc.get("filename", ""),
            page_number=int(doc.get("page_number", 0)),
            section=doc.get("section", "General"),
            rerank_score=doc.get("rerank_score"),
            snippet=" ".join(doc.get("text", "").split())[:220],
        )
        for doc in state.get("relevant_docs", [])
    ]
    trace_log = [TraceEntryModel(**entry) for entry in state.get("trace_log", [])]

    return QueryResponse(
        answer=state.get("answer", ""),
        route=state.get("route", "vectorstore"),
        citations=state.get("citations", []),
        is_grounded=bool(state.get("is_grounded", False)),
        retry_count=int(state.get("retry_count", 0)),
        relevant_docs=relevant_docs,
        trace_log=trace_log,
    )


@app.get("/benchmark", response_model=BenchmarkResponse)
async def benchmark() -> BenchmarkResponse:
    """Return the ablation study Markdown summary table."""
    if not BENCHMARK_SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="Ablation summary not found.")
    return BenchmarkResponse(markdown=BENCHMARK_SUMMARY_PATH.read_text(encoding="utf-8"))
