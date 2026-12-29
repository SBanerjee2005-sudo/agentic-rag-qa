from typing import Any, Literal, TypedDict


class TraceEntry(TypedDict):
    """Execution trace record for a single graph node."""

    node: str
    decision: str
    latency_ms: float


class AgentState(TypedDict):
    """Shared state passed through the self-corrective Agentic RAG workflow."""

    question: str
    current_query: str
    filename_filter: str | None
    route: Literal["vectorstore", "web_search", "direct_answer"]
    retrieved_docs: list[dict[str, Any]]
    relevant_docs: list[dict[str, Any]]
    web_results: list[dict[str, Any]]
    answer: str
    citations: list[str]
    is_grounded: bool
    retry_count: int
    trace_log: list[TraceEntry]
