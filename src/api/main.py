from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from langfuse import get_client
from pydantic import BaseModel, Field

import src.config  # noqa: F401 - ensures .env is loaded
from src.agent.graph import run_agent
from src.agent.nodes import GEMINI_MODEL
from src.ingestion.pipeline import ingest_single_pdf
from src.retrieval.hybrid import COLLECTION_NAME, EMBED_MODEL_NAME
from src.retrieval.reranker import (
    RERANK_MODEL_NAME,
    _get_reranker,
    _get_retriever,
    close_retriever,
)

BENCHMARK_SUMMARY_PATH = Path("data/eval/ablation_summary.md")
RAW_DIR = Path("data/raw")
MAX_UPLOAD_BYTES = 50 * 1024 * 1024


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="User question to answer.")
    filename_filter: str | None = Field(
        default=None,
        description="Optional filename to restrict document retrieval.",
    )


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


class DocumentInfo(BaseModel):
    filename: str
    chunk_count: int
    page_count: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]


class IngestResponse(BaseModel):
    filename: str
    pages_parsed: int
    chunks_added: int
    table_chunks: int
    total_indexed_chunks: int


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
    title="Self-Corrective Agentic RAG API",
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
    state = await run_in_threadpool(
        run_agent,
        payload.question,
        filename_filter=payload.filename_filter,
    )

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
    """Return the ablation study Markdown summary table, or a friendly fallback."""
    if not BENCHMARK_SUMMARY_PATH.exists():
        return BenchmarkResponse(
            markdown="Ablation benchmark summary is not available in this deployment yet."
        )
    return BenchmarkResponse(markdown=BENCHMARK_SUMMARY_PATH.read_text(encoding="utf-8"))


@app.get("/documents", response_model=DocumentsResponse)
async def list_documents() -> DocumentsResponse:
    """Return metadata for all currently indexed documents."""
    retriever = _get_retriever()
    docs = [DocumentInfo(**doc) for doc in retriever.list_documents()]
    return DocumentsResponse(documents=docs)


@app.post("/ingest", response_model=IngestResponse)
async def ingest_document(file: UploadFile = File(...)) -> IngestResponse:
    """Upload a PDF (< 50 MB), parse/chunk it, and incrementally index it."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail="File size exceeds the 50 MB upload limit.",
        )

    safe_name = Path(file.filename).name
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = RAW_DIR / safe_name
    saved_path.write_bytes(content)

    retriever = _get_retriever()
    stats = await run_in_threadpool(
        ingest_single_pdf,
        saved_path,
        retriever=retriever,
    )

    total_indexed = 0
    if retriever.client.collection_exists(COLLECTION_NAME):
        total_indexed = retriever.client.count(
            collection_name=COLLECTION_NAME,
            exact=True,
        ).count

    return IngestResponse(
        filename=stats["filename"],
        pages_parsed=stats["pages_parsed"],
        chunks_added=stats["chunks_added"],
        table_chunks=stats["table_chunks"],
        total_indexed_chunks=total_indexed,
    )
