from typing import Any

import httpx
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT_S = 60.0

SAMPLE_QUESTIONS = [
    "What was NVIDIA revenue and gross margin in fiscal year 2026?",
    "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
    "What was NVIDIA FY2028 actual revenue?",
    "What is the current weather in Kolkata today?",
]

st.set_page_config(page_title="NVIDIA Agentic RAG", layout="wide")


def fetch_health() -> dict[str, Any] | None:
    """Fetch live backend health status."""
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def fetch_benchmark() -> str | None:
    """Fetch ablation benchmark Markdown table from the backend."""
    try:
        resp = httpx.get(f"{API_BASE_URL}/benchmark", timeout=10.0)
        resp.raise_for_status()
        return resp.json().get("markdown", "")
    except Exception:
        return None


def query_backend(question: str) -> dict[str, Any]:
    """Send a question to POST /query with a 60s timeout."""
    resp = httpx.post(
        f"{API_BASE_URL}/query",
        json={"question": question},
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()


def render_badges(meta: dict[str, Any]) -> None:
    """Render clean Route, Grounded, and Retries badges under an assistant answer."""
    route = meta.get("route", "unknown")
    grounded = meta.get("is_grounded", False)
    retries = meta.get("retry_count", 0)
    grounded_label = "Yes" if grounded else "No"
    st.caption(
        f"**Route:** `{route}`  |  **Grounded:** `{grounded_label}`  |  **Retries:** `{retries}`"
    )


if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None

# ---------------- Sidebar ----------------
with st.sidebar:
    st.header("Backend Status")
    health = fetch_health()
    if health and health.get("status") == "ok":
        st.success(f"Status: {health['status'].upper()}")
        col_a, col_b = st.columns(2)
        col_a.metric("Indexed Chunks", health.get("indexed_chunks", 0))
        col_b.metric("LLM Model", health.get("llm_model", "N/A"))
        st.caption(
            f"Embed: `{health.get('embedding_model', 'N/A')}`\n\n"
            f"Reranker: `{health.get('reranker_model', 'N/A')}`"
        )
    else:
        st.error("Backend offline (http://127.0.0.1:8000)")
        st.caption("Start with: `uvicorn src.api.main:app --port 8000`")

    st.divider()
    st.subheader("Sample Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", width="stretch"):
            st.session_state.pending_question = sample_q

    st.divider()
    with st.expander("Ablation Benchmark (V1 vs V2 vs V3)"):
        benchmark_md = fetch_benchmark()
        if benchmark_md:
            st.markdown(benchmark_md)
        else:
            st.info("Benchmark summary unavailable. Ensure the API server is running.")

# ---------------- Main Area ----------------
st.title("NVIDIA 2026 Annual Report — Agentic RAG")

chat_input = st.chat_input("Ask a question about NVIDIA's FY2026 report or live events...")
active_question = chat_input or st.session_state.pending_question
if st.session_state.pending_question is not None:
    st.session_state.pending_question = None

chat_col, inspector_col = st.columns([0.6, 0.4], gap="large")

with chat_col:
    st.subheader("Chat & Cited Answer")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and "meta" in msg:
                render_badges(msg["meta"])

    if active_question:
        st.session_state.messages.append({"role": "user", "content": active_question})
        with st.chat_message("user"):
            st.markdown(active_question)

        with st.chat_message("assistant"):
            with st.status("Running Agentic RAG...", expanded=True) as status:
                try:
                    result = query_backend(active_question)
                    status.update(label="Completed", state="complete", expanded=False)
                except Exception as exc:
                    status.update(label="Request failed", state="error", expanded=True)
                    st.error(f"Error querying backend: {exc}")
                    result = None

            if result is not None:
                answer = result.get("answer", "")
                st.markdown(answer)
                render_badges(result)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "meta": result}
                )
                st.session_state.latest_result = result

with inspector_col:
    st.subheader("Inspector")
    latest = st.session_state.latest_result
    evidence_tab, trace_tab = st.tabs(["Retrieved Evidence", "Agent Trace"])

    with evidence_tab:
        if not latest:
            st.info("Submit a question to inspect retrieved evidence.")
        else:
            docs = latest.get("relevant_docs", [])
            route = latest.get("route", "vectorstore")
            if docs:
                for idx, doc in enumerate(docs, start=1):
                    with st.container(border=True):
                        st.markdown(
                            f"**[{idx}] {doc['filename']} — p. {doc['page_number']}**  \n"
                            f"Section: *{doc['section']}*"
                        )
                        score = doc.get("rerank_score")
                        if score is not None:
                            clamped = max(0.0, min(1.0, float(score)))
                            st.progress(clamped, text=f"Rerank Score: {clamped:.4f}")
                        st.write(doc.get("snippet", ""))
            elif route == "web_search":
                st.info(
                    "This query was routed to **web_search** (live Tavily results), "
                    "so no local PDF chunks were retrieved."
                )
            elif route == "direct_answer":
                st.info(
                    "This query was routed to **direct_answer** (conversational), "
                    "so no retrieval was needed."
                )
            else:
                st.warning("No relevant document chunks passed grading for this query.")

    with trace_tab:
        if not latest:
            st.info("Submit a question to inspect the agent execution trace.")
        else:
            trace_log = latest.get("trace_log", [])
            total_ms = sum(float(step.get("latency_ms", 0.0)) for step in trace_log)
            st.metric("Total End-to-End Latency", f"{total_ms / 1000:.2f} s ({total_ms:.1f} ms)")
            for idx, step in enumerate(trace_log, start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**{idx}. `{step['node']}`** — {step['latency_ms']:.1f} ms  \n"
                        f"{step['decision']}"
                    )
