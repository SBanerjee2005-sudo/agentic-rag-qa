# Self-Corrective Agentic RAG Q&A System

A production-oriented, self-corrective **Agentic Retrieval-Augmented Generation (RAG)** system built over NVIDIA's 2026 Annual Report & Proxy Statement (175 pages, 701 table-safe chunks). The system combines **table-aware PDF ingestion**, **hybrid dense + sparse retrieval with Reciprocal Rank Fusion (RRF)**, **cross-encoder reranking**, a **LangGraph self-corrective agent** with live web-search fallback and grounding verification, **Langfuse OpenTelemetry observability**, a **FastAPI** backend, and a **Streamlit** evidence & trace inspector UI.

## Skills Demonstrated

- **Data Science**: Ablation benchmarking (`Keyword_Hit@5`, `MRR@5`, `Answer_Accuracy`, `Faithfulness`, `Avg_Latency_s`), LLM-as-a-Judge evaluation, and golden dataset curation across factual, table-lookup, multi-hop, unanswerable, and live-web queries.
- **Machine Learning**: Dense semantic retrieval (`BAAI/bge-small-en-v1.5` in Qdrant), BM25Okapi lexical search, Reciprocal Rank Fusion (`rrf_k=60`), and cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L6-v2` with sigmoid normalization).
- **LLMs**: Structured JSON generation with Pydantic schemas (`google-genai` / `gemini-3.5-flash-lite`), prompt-injection-resistant grounding, inline page-level citations, and explicit refusal on unanswerable queries.
- **Agentic AI**: Stateful `LangGraph` workflow (`route_query` → `retrieve_docs` → `grade_documents` → `rewrite_query` / `web_search` → `generate_and_verify`) with a hard-capped self-correction loop (`retry_count < 2`).
- **AI Engineering**: Table-safe Markdown PDF parsing (`pymupdf4llm` + `tiktoken`), FastAPI async lifespan + threadpool execution, Streamlit inspector UI, OpenTelemetry Langfuse tracing, `pytest` API tests, and Docker packaging.

## Architecture

```mermaid
flowchart TD
    A["PDF Ingestion (pymupdf4llm + Table-Safe Chunker)"] --> B["Hybrid Search (Qdrant BGE + BM25 + RRF)"]
    B --> C["Cross-Encoder Reranker (ms-marco-MiniLM-L6-v2)"]
    C --> D["LangGraph: route_query"]
    D -->|vectorstore| E["retrieve_docs"]
    D -->|web_search| F["web_search (Tavily)"]
    D -->|direct_answer| H["generate_and_verify"]
    E --> G["grade_documents"]
    G -->|relevant_docs found| H
    G -->|"no relevant docs & retry < 2"| I["rewrite_query"]
    I --> E
    F --> H
    H -->|"ungrounded & retry < 2"| I
    H -->|"grounded or retries exhausted"| J["FastAPI + Streamlit + Langfuse"]
```

## Ablation Benchmark Results

Evaluated on a verified 20-question golden dataset (`data/eval/golden_dataset.json`: 6 factual, 6 table-lookup, 4 multi-hop, 2 unanswerable, 2 live web search):

| Pipeline | Keyword_Hit@5 | MRR@5 | Answer_Accuracy | Faithfulness | Avg_Latency_s |
|---|---:|---:|---:|---:|---:|
| V1_Naive_Dense | 62.5% | 0.589 | 45.0% | 95.0% | 4.04s |
| V2_Hybrid_Rerank | 93.8% | 0.844 | 85.0% | 90.0% | 7.89s |
| V3_Agentic_RAG | 87.5% | 0.781 | 80.0% | 95.0% | 12.17s |

### Engineering Takeaways
- **Hybrid + Rerank drives a massive recall & accuracy jump**: Adding BM25 + RRF + cross-encoder reranking (`V2_Hybrid_Rerank`) lifted `Keyword_Hit@5` from `62.5%` to `93.8%`, `MRR@5` from `0.589` to `0.844`, and `Answer_Accuracy` from `45.0%` to `85.0%` over naive dense retrieval (`V1_Naive_Dense`), proving that lexical matching and cross-encoder scoring are critical for financial tables and exact figures.
- **Faithfulness vs. recall trade-off in agentic grading**: `V3_Agentic_RAG` achieved the highest `Faithfulness` (`95.0%`, tied with `V1`) while supporting live `web_search` routing and strict refusal on unanswerable questions, at the cost of slightly lower `Keyword_Hit@5` (`87.5%`) when the strict `grade_documents` filter pruned borderline chunks.
- **Latency vs. capability trade-off**: Single-shot `V1_Naive_Dense` is fastest (`4.04s`), `V2_Hybrid_Rerank` adds ~3.8s for cross-encoder scoring (`7.89s`), and `V3_Agentic_RAG` averages `12.17s` due to multi-step routing, grading, verification, and retry loops—making `V3` ideal when auditability, grounding verification, and live web fallback matter most.

## Quickstart (Windows CMD)

1. **Create and activate virtual environment, then install dependencies:**
   ```cmd
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Configure environment variables:**
   ```cmd
   copy .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `TAVILY_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and `LANGFUSE_BASE_URL` in `.env`.

3. **Run the ingestion & indexing pipeline:**
   ```cmd
   .venv\Scripts\python.exe -m src.ingestion.parser
   .venv\Scripts\python.exe -m src.ingestion.chunker
   .venv\Scripts\python.exe -m src.retrieval.hybrid
   ```

4. **Run API tests:**
   ```cmd
   .venv\Scripts\python.exe -m pytest tests\test_api.py -v
   ```

5. **Launch the FastAPI backend and Streamlit UI (in two terminals):**
   ```cmd
   .venv\Scripts\uvicorn.exe src.api.main:app --port 8000
   ```
   ```cmd
   .venv\Scripts\streamlit.exe run ui\app.py
   ```
