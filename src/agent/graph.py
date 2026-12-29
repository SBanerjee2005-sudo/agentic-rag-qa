from typing import Any, Literal

from langgraph.graph import END, START, StateGraph

import src.config  # noqa: F401 - ensures .env is loaded into os.environ
from langfuse import get_client, observe

from src.agent.nodes import (
    generate_and_verify,
    grade_documents,
    retrieve_docs,
    rewrite_query,
    route_query,
    web_search,
)
from src.agent.state import AgentState

MAX_RETRIES = 2


def _route_after_classifier(
    state: AgentState,
) -> Literal["retrieve_docs", "web_search", "generate_and_verify"]:
    route = state.get("route", "vectorstore")
    if route == "web_search":
        return "web_search"
    if route == "direct_answer":
        return "generate_and_verify"
    return "retrieve_docs"


def _route_after_grading(
    state: AgentState,
) -> Literal["generate_and_verify", "rewrite_query"]:
    if state.get("relevant_docs"):
        return "generate_and_verify"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "rewrite_query"
    return "generate_and_verify"


def _route_after_verify(
    state: AgentState,
) -> Literal["rewrite_query", "__end__"]:
    if state.get("is_grounded", False):
        return END
    if state.get("route") == "vectorstore" and state.get("retry_count", 0) < MAX_RETRIES:
        return "rewrite_query"
    return END


def build_graph():
    """Compile and return the self-corrective Agentic RAG StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("route_query", route_query)
    builder.add_node("retrieve_docs", retrieve_docs)
    builder.add_node("grade_documents", grade_documents)
    builder.add_node("rewrite_query", rewrite_query)
    builder.add_node("web_search", web_search)
    builder.add_node("generate_and_verify", generate_and_verify)

    builder.add_edge(START, "route_query")
    builder.add_conditional_edges(
        "route_query",
        _route_after_classifier,
        {
            "retrieve_docs": "retrieve_docs",
            "web_search": "web_search",
            "generate_and_verify": "generate_and_verify",
        },
    )
    builder.add_edge("retrieve_docs", "grade_documents")
    builder.add_conditional_edges(
        "grade_documents",
        _route_after_grading,
        {
            "generate_and_verify": "generate_and_verify",
            "rewrite_query": "rewrite_query",
        },
    )
    builder.add_edge("rewrite_query", "retrieve_docs")
    builder.add_edge("web_search", "generate_and_verify")
    builder.add_conditional_edges(
        "generate_and_verify",
        _route_after_verify,
        {
            "rewrite_query": "rewrite_query",
            END: END,
        },
    )

    return builder.compile()


agent_app = build_graph()


@observe(name="agentic_rag_run")
def run_agent(
    question: str,
    filename_filter: str | None = None,
) -> dict[str, Any]:
    """Execute the Agentic RAG graph on a user question and return the final state."""
    initial_state: AgentState = {
        "question": question,
        "current_query": question,
        "filename_filter": filename_filter,
        "route": "vectorstore",
        "retrieved_docs": [],
        "relevant_docs": [],
        "web_results": [],
        "answer": "",
        "citations": [],
        "is_grounded": False,
        "retry_count": 0,
        "trace_log": [],
    }
    return agent_app.invoke(initial_state)


def main() -> None:
    test_questions = [
        "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
        "What was NVIDIA CEO Jen-Hsun Huang total compensation in fiscal year 2026?",
        "What is the current weather in Kolkata today?",
    ]

    for question in test_questions:
        print(f"\nQuestion: {question}")
        print("=" * 80)
        result = run_agent(question)
        print(f"Answer: {result['answer']}")
        print(f"Citations: {result['citations']}")
        print(f"Grounded: {result['is_grounded']} | Retries: {result['retry_count']}")
        print("Trace:")
        for step in result["trace_log"]:
            print(
                f"  - {step['node']}: {step['decision']} ({step['latency_ms']:.1f} ms)"
            )


if __name__ == "__main__":
    main()
    get_client().flush()
