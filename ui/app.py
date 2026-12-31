import html
import os
import re
import sys
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from dotenv import load_dotenv
import httpx
import streamlit as st

load_dotenv()
try:
    for _k, _v in st.secrets.items():
        if isinstance(_v, (str, int, float, bool)):
            os.environ.setdefault(str(_k), str(_v))
except Exception:
    pass

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
STANDALONE_MODE = os.getenv("STANDALONE_MODE", "false").lower() == "true"
REQUEST_TIMEOUT_S = 60.0
INGEST_TIMEOUT_S = 180.0
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

SAMPLE_QUESTIONS = [
    "What was NVIDIA revenue and gross margin in fiscal year 2026?",
    "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
    "What was NVIDIA FY2028 actual revenue?",
    "What is the current weather in Kolkata today?",
]

st.set_page_config(page_title="Self-Corrective Agentic RAG", layout="wide")

CUSTOM_CSS = """
<style>
    /* Hide Streamlit default chrome */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stToolbar"] {visibility: hidden;}
    [data-testid="stDecoration"] {display: none;}
    .stDeployButton {display: none;}

    /* Tighten page padding */
    .block-container {
        padding-top: 1.1rem;
        padding-bottom: 0.75rem;
        padding-left: 1.75rem;
        padding-right: 1.75rem;
    }

    /* Hero header */
    .hero-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        background: linear-gradient(90deg, #F3F4F6 0%, #10B981 55%, #34D399 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        line-height: 1.2;
    }
    .hero-subtitle {
        color: #9CA3AF;
        font-size: 0.9rem;
        margin-top: 0.2rem;
        margin-bottom: 0.55rem;
    }

    /* Inline status & metadata pills */
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        align-items: center;
        margin-top: 0.25rem;
        margin-bottom: 0.35rem;
    }
    .pill {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        font-size: 0.76rem;
        font-weight: 500;
        background: #1F2937;
        color: #E5E7EB;
        border: 1px solid #374151;
    }
    .pill-emerald {
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border-color: rgba(16, 185, 129, 0.4);
    }
    .pill-blue {
        background: rgba(59, 130, 246, 0.14);
        color: #60A5FA;
        border-color: rgba(59, 130, 246, 0.4);
    }
    .pill-amber {
        background: rgba(245, 158, 11, 0.14);
        color: #FBBF24;
        border-color: rgba(245, 158, 11, 0.4);
    }
    .pill-red {
        background: rgba(239, 68, 68, 0.14);
        color: #F87171;
        border-color: rgba(239, 68, 68, 0.4);
    }
    .pill-gray {
        background: rgba(107, 114, 128, 0.18);
        color: #D1D5DB;
        border-color: rgba(107, 114, 128, 0.45);
    }

    /* Knowledge base cards */
    .kb-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 0.55rem;
        padding: 0.55rem 0.7rem;
        margin-bottom: 0.4rem;
    }
    .kb-title {
        color: #F3F4F6;
        font-size: 0.82rem;
        font-weight: 600;
        word-break: break-word;
    }
    .kb-meta {
        color: #9CA3AF;
        font-size: 0.74rem;
        margin-top: 0.15rem;
    }

    /* Evidence & trace cards */
    .evidence-card {
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 0.6rem;
        padding: 0.75rem 0.85rem;
        margin-bottom: 0.65rem;
    }
    .evidence-section {
        color: #9CA3AF;
        font-size: 0.78rem;
        margin-top: 0.25rem;
        margin-bottom: 0.35rem;
    }
    .evidence-snippet {
        color: #D1D5DB;
        font-size: 0.82rem;
        line-height: 1.45;
        margin-top: 0.35rem;
    }

    /* Trace step flow */
    .flow-wrap {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.3rem;
        margin-bottom: 0.75rem;
        padding: 0.55rem 0.65rem;
        background: #111827;
        border: 1px solid #1F2937;
        border-radius: 0.55rem;
    }
    .flow-node {
        padding: 0.18rem 0.5rem;
        border-radius: 0.35rem;
        font-size: 0.74rem;
        font-family: monospace;
        background: rgba(16, 185, 129, 0.14);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.35);
    }
    .flow-arrow {
        color: #6B7280;
        font-size: 0.8rem;
    }
    .latency-bar-bg {
        width: 100%;
        height: 6px;
        background: #1F2937;
        border-radius: 9999px;
        overflow: hidden;
        margin-top: 0.35rem;
    }
    .latency-bar-fill {
        height: 100%;
        background: linear-gradient(90deg, #10B981, #34D399);
        border-radius: 9999px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_resource
def get_standalone_retriever():
    """Load and cache the shared HybridRetriever once in standalone mode."""
    from src.retrieval.reranker import _get_reranker, _get_retriever

    retriever = _get_retriever()
    retriever._ensure_bm25_loaded()
    _get_reranker()
    return retriever


def fetch_health() -> dict[str, Any] | None:
    """Fetch live backend health status."""
    if STANDALONE_MODE:
        from src.agent.nodes import GEMINI_MODEL
        from src.retrieval.hybrid import COLLECTION_NAME, EMBED_MODEL_NAME
        from src.retrieval.reranker import RERANK_MODEL_NAME

        retriever = get_standalone_retriever()
        count = 0
        if retriever.client.collection_exists(COLLECTION_NAME):
            count = retriever.client.count(collection_name=COLLECTION_NAME, exact=True).count
        return {
            "status": "ok",
            "indexed_chunks": count,
            "llm_model": GEMINI_MODEL,
            "embedding_model": EMBED_MODEL_NAME,
            "reranker_model": RERANK_MODEL_NAME,
        }
    try:
        resp = httpx.get(f"{API_BASE_URL}/health", timeout=5.0)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def fetch_documents() -> list[dict[str, Any]]:
    """Fetch list of indexed documents."""
    if STANDALONE_MODE:
        return get_standalone_retriever().list_documents()
    try:
        resp = httpx.get(f"{API_BASE_URL}/documents", timeout=10.0)
        resp.raise_for_status()
        return resp.json().get("documents", [])
    except Exception:
        return []


def fetch_benchmark() -> str | None:
    """Fetch ablation benchmark Markdown table."""
    if STANDALONE_MODE:
        summary_path = ROOT_DIR / "data" / "eval" / "ablation_summary.md"
        if summary_path.exists():
            return summary_path.read_text(encoding="utf-8")
        return "Ablation benchmark summary is not available in this deployment yet."
    try:
        resp = httpx.get(f"{API_BASE_URL}/benchmark", timeout=10.0)
        resp.raise_for_status()
        return resp.json().get("markdown", "")
    except Exception:
        return None


def ingest_pdf(uploaded_file: Any) -> dict[str, Any]:
    """Upload a PDF to the backend or ingest directly in standalone mode."""
    if STANDALONE_MODE:
        from src.ingestion.pipeline import ingest_single_pdf

        raw_bytes = uploaded_file.getvalue()
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise ValueError("File size exceeds the 50 MB upload limit.")
        safe_name = Path(uploaded_file.name).name
        if not safe_name.lower().endswith(".pdf"):
            raise ValueError("Only .pdf files are supported.")

        raw_dir = ROOT_DIR / "data" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        saved_path = raw_dir / safe_name
        saved_path.write_bytes(raw_bytes)

        retriever = get_standalone_retriever()
        return ingest_single_pdf(saved_path, retriever=retriever)

    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            "application/pdf",
        )
    }
    resp = httpx.post(
        f"{API_BASE_URL}/ingest",
        files=files,
        timeout=INGEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()


def query_backend(question: str, filename_filter: str | None = None) -> dict[str, Any]:
    """Send a question to POST /query or run_agent directly in standalone mode."""
    if STANDALONE_MODE:
        from langfuse import get_client
        from src.agent.graph import run_agent

        get_standalone_retriever()
        state = run_agent(question, filename_filter=filename_filter)
        try:
            get_client().flush()
        except Exception:
            pass
        relevant_docs = [
            {
                "filename": doc.get("filename", ""),
                "page_number": int(doc.get("page_number", 0)),
                "section": doc.get("section", "General"),
                "rerank_score": doc.get("rerank_score"),
                "snippet": " ".join(doc.get("text", "").split())[:220],
            }
            for doc in state.get("relevant_docs", [])
        ]
        return {
            "answer": state.get("answer", ""),
            "route": state.get("route", "vectorstore"),
            "citations": state.get("citations", []),
            "is_grounded": bool(state.get("is_grounded", False)),
            "retry_count": int(state.get("retry_count", 0)),
            "relevant_docs": relevant_docs,
            "trace_log": state.get("trace_log", []),
        }

    resp = httpx.post(
        f"{API_BASE_URL}/query",
        json={"question": question, "filename_filter": filename_filter},
        timeout=REQUEST_TIMEOUT_S,
    )
    resp.raise_for_status()
    return resp.json()


def clean_snippet(text: str) -> str:
    """Strip HTML tags and Markdown heading hashes for compact evidence card display."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    cleaned = re.sub(r"(^|\s)#{1,6}\s+", r"\1", cleaned)
    return " ".join(cleaned.split())


def render_answer_pills(meta: dict[str, Any]) -> None:
    """Render styled HTML pill badges for Route, Grounded, Retries, and Total Latency."""
    route = meta.get("route", "unknown")
    route_cls = {
        "vectorstore": "pill-emerald",
        "web_search": "pill-blue",
        "direct_answer": "pill-gray",
    }.get(route, "pill-gray")

    grounded = bool(meta.get("is_grounded", False))
    grounded_cls = "pill-emerald" if grounded else "pill-amber"
    grounded_txt = "✓ Verified" if grounded else "⚠ Unverified"

    retries = int(meta.get("retry_count", 0))
    trace_log = meta.get("trace_log", [])
    total_s = sum(float(step.get("latency_ms", 0.0)) for step in trace_log) / 1000.0

    st.markdown(
        f"""
        <div class="pill-row">
            <span class="pill {route_cls}">Route: {html.escape(route)}</span>
            <span class="pill {grounded_cls}">{grounded_txt}</span>
            <span class="pill">Retries: {retries}</span>
            <span class="pill">Latency: {total_s:.2f}s</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if "messages" not in st.session_state:
    st.session_state.messages = []
if "latest_result" not in st.session_state:
    st.session_state.latest_result = None
if "pending_question" not in st.session_state:
    st.session_state.pending_question = None
if "ingest_notice" not in st.session_state:
    st.session_state.ingest_notice = None

health = fetch_health()
documents = fetch_documents()

# ---------------- Sidebar ----------------
with st.sidebar:
    st.subheader("Live PDF Upload")
    if st.session_state.ingest_notice:
        st.success(st.session_state.ingest_notice)
        st.session_state.ingest_notice = None

    uploaded_pdf = st.file_uploader("Upload a PDF", type=["pdf"])
    if st.button(
        "Ingest PDF",
        type="primary",
        width="stretch",
        disabled=uploaded_pdf is None,
    ):
        if uploaded_pdf is not None:
            with st.spinner("Parsing, chunking, and indexing PDF..."):
                try:
                    ingest_res = ingest_pdf(uploaded_pdf)
                    st.session_state.ingest_notice = (
                        f"Ingested **{ingest_res['filename']}**: "
                        f"{ingest_res['pages_parsed']} pages, "
                        f"{ingest_res['chunks_added']} chunks added "
                        f"({ingest_res['table_chunks']} table chunks)."
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Ingestion failed: {exc}")

    st.divider()
    st.subheader("Knowledge Base")
    if documents:
        for doc in documents:
            fname = html.escape(doc["filename"])
            st.markdown(
                f"""
                <div class="kb-card">
                    <div class="kb-title">{fname}</div>
                    <div class="kb-meta">{doc['page_count']} pages &bull; {doc['chunk_count']} chunks</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("No PDFs indexed yet — upload a PDF above to start!")

    selected_scope = st.selectbox(
        "Search Scope",
        options=["All Documents"] + [doc["filename"] for doc in documents],
    )

    st.divider()
    st.subheader("Sample Questions")
    for idx, sample_q in enumerate(SAMPLE_QUESTIONS):
        if st.button(sample_q, key=f"sample_{idx}", width="stretch"):
            st.session_state.pending_question = sample_q

    st.divider()
    st.subheader("Models")
    if health:
        st.markdown(
            f"""
            <div class="kb-card">
                <div class="kb-meta"><strong>Embed:</strong> {html.escape(str(health.get('embedding_model', 'N/A')))}</div>
                <div class="kb-meta"><strong>Reranker:</strong> {html.escape(str(health.get('reranker_model', 'N/A')))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.caption("Backend offline")

# ---------------- Top Hero Bar ----------------
hero_left, hero_right = st.columns([0.85, 0.15], vertical_alignment="center")
with hero_left:
    st.markdown('<h1 class="hero-title">Self-Corrective Agentic RAG</h1>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-subtitle">'
        "Multi-Document Q&amp;A with Hybrid Search, Reranking, Self-Correction &amp; Live Web Fallback"
        "</div>",
        unsafe_allow_html=True,
    )
    if health and health.get("status") == "ok":
        llm_name = html.escape(str(health.get("llm_model", "N/A")))
        chunk_count = int(health.get("indexed_chunks", 0))
        doc_count = len(documents)
        status_label = "&#9679; Standalone Mode" if STANDALONE_MODE else "&#9679; API Online"
        st.markdown(
            f"""
            <div class="pill-row">
                <span class="pill pill-emerald">{status_label}</span>
                <span class="pill">{chunk_count} Chunks</span>
                <span class="pill">{doc_count} Docs</span>
                <span class="pill">LLM: {llm_name}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="pill-row"><span class="pill pill-red">&#9679; API Offline (127.0.0.1:8000)</span></div>',
            unsafe_allow_html=True,
        )

with hero_right:
    if st.button("Clear Chat", width="stretch"):
        st.session_state.messages = []
        st.session_state.latest_result = None
        st.session_state.pending_question = None
        st.rerun()

# ---------------- Main Workspace (60% Chat / 40% Inspector) ----------------
chat_col, inspector_col = st.columns([0.6, 0.4], gap="large")
filename_filter = None if selected_scope == "All Documents" else selected_scope

chat_input = st.chat_input(
    "Ask a question about your indexed documents or live events..."
)
active_question = chat_input or st.session_state.pending_question
if st.session_state.pending_question is not None:
    st.session_state.pending_question = None

with chat_col:
    st.markdown("**Chat & Cited Answer**")
    chat_container = st.container(height=420, border=True)
    with chat_container:
        if not st.session_state.messages and not active_question:
            st.info(
                "Ask a question below or pick a sample question from the sidebar to begin."
            )

        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and "meta" in msg:
                    render_answer_pills(msg["meta"])

        if active_question:
            st.session_state.messages.append({"role": "user", "content": active_question})
            with st.chat_message("user"):
                st.markdown(active_question)

            with st.chat_message("assistant"):
                with st.status("Running Agentic RAG...", expanded=True) as status:
                    try:
                        result = query_backend(
                            active_question,
                            filename_filter=filename_filter,
                        )
                        status.update(label="Completed", state="complete", expanded=False)
                    except Exception as exc:
                        status.update(label="Request failed", state="error", expanded=True)
                        st.error(f"Error querying backend: {exc}")
                        result = None

                if result is not None:
                    answer = result.get("answer", "")
                    st.session_state.messages.append(
                        {"role": "assistant", "content": answer, "meta": result}
                    )
                    st.session_state.latest_result = result
                    st.rerun()

with inspector_col:
    st.markdown("**Inspector**")
    inspector_container = st.container(height=420, border=True)
    with inspector_container:
        latest = st.session_state.latest_result
        evidence_tab, trace_tab, bench_tab = st.tabs(
            ["Evidence", "Trace", "Benchmark"]
        )

        with evidence_tab:
            if not latest:
                st.info("Submit a question to inspect retrieved evidence.")
            else:
                docs = latest.get("relevant_docs", [])
                route = latest.get("route", "vectorstore")
                if docs:
                    for idx, doc in enumerate(docs, start=1):
                        fname = html.escape(str(doc.get("filename", "")))
                        page_no = int(doc.get("page_number", 0))
                        section = html.escape(str(doc.get("section", "General")))
                        snippet = html.escape(clean_snippet(doc.get("snippet", "")))
                        score = doc.get("rerank_score")
                        with st.container(border=True):
                            st.markdown(
                                f'<div class="pill-row">'
                                f'<span class="pill pill-emerald">[{idx}] {fname} &bull; p. {page_no}</span>'
                                f"</div>"
                                f'<div class="evidence-section">Section: {section}</div>',
                                unsafe_allow_html=True,
                            )
                            if score is not None:
                                clamped = max(0.0, min(1.0, float(score)))
                                st.progress(clamped, text=f"Confidence: {clamped:.4f}")
                            st.markdown(
                                f'<div class="evidence-snippet">{snippet}</div>',
                                unsafe_allow_html=True,
                            )
                elif route == "web_search":
                    st.info(
                        "Routed to **web_search** (live Tavily results); no local PDF chunks were used."
                    )
                elif route == "direct_answer":
                    st.info(
                        "Routed to **direct_answer** (conversational); no document retrieval needed."
                    )
                else:
                    st.warning("No relevant document chunks passed grading for this query.")

        with trace_tab:
            if not latest:
                st.info("Submit a question to inspect the agent execution trace.")
            else:
                trace_log = latest.get("trace_log", [])
                if trace_log:
                    flow_parts = []
                    for i, step in enumerate(trace_log):
                        if i > 0:
                            flow_parts.append('<span class="flow-arrow">&rarr;</span>')
                        flow_parts.append(
                            f'<span class="flow-node">{html.escape(str(step["node"]))}</span>'
                        )
                    st.markdown(
                        f'<div class="flow-wrap">{"".join(flow_parts)}</div>',
                        unsafe_allow_html=True,
                    )

                    total_ms = sum(float(step.get("latency_ms", 0.0)) for step in trace_log)
                    max_ms = max(
                        max((float(s.get("latency_ms", 0.0)) for s in trace_log), default=1.0),
                        1.0,
                    )
                    st.caption(f"**Total End-to-End Latency:** {total_ms / 1000:.2f}s ({total_ms:.1f} ms)")

                    for idx, step in enumerate(trace_log, start=1):
                        latency_ms = float(step.get("latency_ms", 0.0))
                        pct = max(3, min(100, int((latency_ms / max_ms) * 100)))
                        node_name = html.escape(str(step.get("node", "")))
                        decision = html.escape(str(step.get("decision", "")))
                        st.markdown(
                            f"""
                            <div class="evidence-card">
                                <div style="display:flex; justify-content:space-between; align-items:center;">
                                    <span style="font-weight:600; font-size:0.84rem; color:#F3F4F6;">{idx}. <code>{node_name}</code></span>
                                    <span class="pill">{latency_ms:.1f} ms</span>
                                </div>
                                <div class="evidence-section" style="margin-top:0.3rem;">{decision}</div>
                                <div class="latency-bar-bg">
                                    <div class="latency-bar-fill" style="width:{pct}%;"></div>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No trace steps recorded.")

        with bench_tab:
            benchmark_md = fetch_benchmark()
            if benchmark_md:
                st.markdown(benchmark_md)
            else:
                st.info("Benchmark summary unavailable. Ensure the API server is running.")
