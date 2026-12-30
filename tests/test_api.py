from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from src.api.main import app


def test_api_endpoints() -> None:
    mock_agent_state = {
        "question": "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
        "current_query": "What charge did NVIDIA incur in Q1 FY26 due to H20 export controls?",
        "route": "vectorstore",
        "retrieved_docs": [],
        "relevant_docs": [
            {
                "filename": "2026-Annual-Report-Web.pdf",
                "page_number": 114,
                "section": "Export Controls",
                "rerank_score": 0.9854,
                "text": "NVIDIA incurred a $4.5 billion charge in Q1 FY26 associated with H20.",
            }
        ],
        "web_results": [],
        "answer": "NVIDIA incurred a $4.5 billion charge in Q1 FY26 [2026-Annual-Report-Web.pdf, p. 114].",
        "citations": ["2026-Annual-Report-Web.pdf, p. 114"],
        "is_grounded": True,
        "retry_count": 0,
        "trace_log": [
            {"node": "route_query", "decision": "vectorstore", "latency_ms": 120.5},
            {"node": "retrieve_docs", "decision": "retrieved 5 chunks", "latency_ms": 45.2},
            {"node": "generate_and_verify", "decision": "grounded=True", "latency_ms": 210.0},
        ],
    }

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert isinstance(health_data["indexed_chunks"], int)
        assert health_data["indexed_chunks"] >= 0
        assert "llm_model" in health_data

        bench_resp = client.get("/benchmark")
        assert bench_resp.status_code == 200
        bench_data = bench_resp.json()
        assert "V3_Agentic_RAG" in bench_data["markdown"]

        docs_resp = client.get("/documents")
        assert docs_resp.status_code == 200
        docs_data = docs_resp.json()
        assert isinstance(docs_data["documents"], list)
        assert len(docs_data["documents"]) >= 1
        assert "filename" in docs_data["documents"][0]

        with patch("src.api.main.run_agent", return_value=mock_agent_state) as mocked:
            query_resp = client.post(
                "/query",
                json={"question": mock_agent_state["question"]},
            )
            assert query_resp.status_code == 200
            mocked.assert_called_once_with(
                mock_agent_state["question"],
                filename_filter=None,
            )

            query_data = query_resp.json()
            assert query_data["route"] == "vectorstore"
            assert query_data["is_grounded"] is True
            assert query_data["retry_count"] == 0
            assert len(query_data["relevant_docs"]) == 1
            assert query_data["relevant_docs"][0]["page_number"] == 114
            assert len(query_data["trace_log"]) == 3

        with patch("src.api.main.run_agent", return_value=mock_agent_state) as mocked_filtered:
            filtered_resp = client.post(
                "/query",
                json={
                    "question": mock_agent_state["question"],
                    "filename_filter": "2026-Annual-Report-Web.pdf",
                },
            )
            assert filtered_resp.status_code == 200
            mocked_filtered.assert_called_once_with(
                mock_agent_state["question"],
                filename_filter="2026-Annual-Report-Web.pdf",
            )

        bad_ingest = client.post(
            "/ingest",
            files={"file": ("notes.txt", b"not a pdf", "text/plain")},
        )
        assert bad_ingest.status_code == 400

        dummy_pdf_name = "_test_dummy_upload.pdf"
        dummy_raw_path = Path("data/raw") / dummy_pdf_name
        mock_ingest_stats = {
            "filename": dummy_pdf_name,
            "pages_parsed": 2,
            "chunks_added": 4,
            "table_chunks": 1,
        }
        try:
            with patch("src.api.main.ingest_single_pdf", return_value=mock_ingest_stats) as mocked_ingest:
                ingest_resp = client.post(
                    "/ingest",
                    files={"file": (dummy_pdf_name, b"%PDF-1.4 dummy", "application/pdf")},
                )
                assert ingest_resp.status_code == 200
                mocked_ingest.assert_called_once()
                ingest_data = ingest_resp.json()
                assert ingest_data["filename"] == dummy_pdf_name
                assert ingest_data["pages_parsed"] == 2
                assert ingest_data["chunks_added"] == 4
                assert ingest_data["table_chunks"] == 1
                assert ingest_data["total_indexed_chunks"] == health_data["indexed_chunks"]
        finally:
            if dummy_raw_path.exists():
                dummy_raw_path.unlink()
