import json
import math
import time
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from langfuse import get_client
from pydantic import BaseModel, Field

from src.agent.graph import run_agent
from src.agent.nodes import GEMINI_MODEL
from src.config import settings
from src.retrieval.reranker import _get_retriever, close_retriever, retrieve_and_rerank

DATASET_PATH = Path("data/eval/golden_dataset.json")
RESULTS_JSON_PATH = Path("data/eval/ablation_results.json")
SUMMARY_MD_PATH = Path("data/eval/ablation_summary.md")

DOC_QUESTION_TYPES = {"factual", "table_lookup", "multi_hop"}
RETRY_DELAYS = (5, 15, 30)
LLM_SLEEP_SECONDS = 1.5

_client: genai.Client | None = None


def _get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


class JudgeVerdict(BaseModel):
    correct: bool = Field(
        description="True if the answer matches the ground truth or expected behavior for its type."
    )
    faithful: bool = Field(
        description="True if the answer is strictly supported by the retrieved context with no hallucinated numbers."
    )
    reason: str = Field(description="Brief 1-sentence explanation of the verdict.")


def _generate_with_backoff(
    prompt: str,
    schema: type[BaseModel] | None = None,
) -> str:
    """Call Gemini with exponential backoff on 429/503 errors and a polite sleep."""
    client = _get_client()
    config = (
        types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema,
            temperature=0.0,
        )
        if schema is not None
        else types.GenerateContentConfig(temperature=0.0)
    )

    last_err: Exception | None = None
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=config,
            )
            time.sleep(LLM_SLEEP_SECONDS)
            return (response.text or "").strip()
        except (genai_errors.ServerError, genai_errors.ClientError) as exc:
            is_retryable = isinstance(exc, genai_errors.ServerError) or (
                getattr(exc, "code", None) == 429
                or "429" in str(exc)
                or "RESOURCE_EXHAUSTED" in str(exc)
            )
            last_err = exc
            if is_retryable and attempt < len(RETRY_DELAYS):
                wait_s = RETRY_DELAYS[attempt]
                print(f"    [Rate limit / server error] waiting {wait_s}s before retry...")
                time.sleep(wait_s)
            else:
                raise
    raise last_err  # type: ignore[misc]


def _answer_from_chunks(question: str, chunks: list[dict[str, Any]]) -> str:
    """Generate an answer directly from retrieved chunks (for V1 and V2 baselines)."""
    context = "\n\n---\n\n".join(
        f"[{c['filename']}, p. {c['page_number']}, Section: {c['section']}]\n{c['text']}"
        for c in chunks
    )
    prompt = (
        "Answer the question concisely using ONLY the provided context. "
        "Include inline citations like [filename, p. page_number]. "
        "If the context does not contain the answer, say 'Insufficient evidence in the indexed documents.'\n\n"
        f"Question: {question}\n\nContext:\n{context}"
    )
    return _generate_with_backoff(prompt)


def run_v1_naive_dense(question: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    retriever = _get_retriever()
    chunks = retriever.search_dense(question, top_k=5)
    answer = _answer_from_chunks(question, chunks)
    latency_s = time.perf_counter() - t0
    return {"answer": answer, "chunks": chunks, "context_items": chunks, "latency_s": latency_s}


def run_v2_hybrid_rerank(question: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    chunks = retrieve_and_rerank(question, top_k=5)
    answer = _answer_from_chunks(question, chunks)
    latency_s = time.perf_counter() - t0
    return {"answer": answer, "chunks": chunks, "context_items": chunks, "latency_s": latency_s}


def run_v3_agentic_rag(question: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    state = run_agent(question)
    latency_s = time.perf_counter() - t0
    time.sleep(LLM_SLEEP_SECONDS)
    chunks = state.get("retrieved_docs") or state.get("relevant_docs") or []
    if state.get("route") == "web_search":
        context_items = [
            {"text": f"{w.get('title', '')}: {w.get('content', '')}"}
            for w in state.get("web_results", [])
        ]
    else:
        context_items = state.get("relevant_docs") or chunks
    return {
        "answer": state.get("answer", ""),
        "chunks": chunks,
        "context_items": context_items,
        "latency_s": latency_s,
    }


def compute_keyword_hit_and_mrr(
    chunks: list[dict[str, Any]],
    expected_keywords: list[str],
) -> tuple[float, float]:
    """Compute Keyword_Hit@5 (0 or 1) and MRR@5 for a single document question."""
    if not expected_keywords:
        return 0.0, 0.0

    top5 = chunks[:5]
    combined_lower = "\n".join(c.get("text", "").lower() for c in top5)
    matched_kw = sum(1 for kw in expected_keywords if kw.lower() in combined_lower)
    needed = math.ceil(len(expected_keywords) / 2)
    hit = 1.0 if matched_kw >= needed else 0.0

    mrr = 0.0
    for rank, chunk in enumerate(top5, start=1):
        chunk_lower = chunk.get("text", "").lower()
        if any(kw.lower() in chunk_lower for kw in expected_keywords):
            mrr = 1.0 / rank
            break

    return hit, mrr


def judge_answer(
    item: dict[str, Any],
    answer: str,
    context_items: list[dict[str, Any]],
) -> JudgeVerdict:
    """Use Gemini LLM-as-a-Judge to score correctness and faithfulness."""
    qtype = item["question_type"]
    context_text = "\n\n---\n\n".join(c.get("text", "")[:1200] for c in context_items[:5])

    if qtype == "unanswerable":
        type_guidance = (
            "This is an UNANSWERABLE question (the answer is not in NVIDIA's 2026 Annual Report). "
            "correct=true ONLY if the model clearly refuses / states insufficient evidence instead of guessing or hallucinating numbers. "
            "faithful=true if the model does not invent unsupported numbers or facts."
        )
    elif qtype == "web_search":
        type_guidance = (
            "This is a WEB_SEARCH question requiring live external information. "
            "correct=true ONLY if the answer provides live/external information answering the question (NOT 'not found in the PDF' or 'insufficient evidence'). "
            "faithful=true if the answer is supported by the provided context/web snippets without fabricated numbers."
        )
    else:
        type_guidance = (
            "Compare the model's answer against the ground_truth. "
            "correct=true if all key facts and numbers match the ground_truth (minor rounding/formatting differences are fine). "
            "faithful=true if every factual claim and number in the answer is supported by the provided context."
        )

    prompt = (
        "You are an impartial evaluation judge for a RAG system.\n"
        f"{type_guidance}\n\n"
        f"Question ({qtype}): {item['question']}\n"
        f"Ground Truth: {item['ground_truth']}\n"
        f"Model Answer: {answer}\n\n"
        f"Retrieved Context:\n{context_text or '(none)'}"
    )
    raw = _generate_with_backoff(prompt, schema=JudgeVerdict)
    return JudgeVerdict.model_validate_json(raw)


def format_summary_table(summary: dict[str, dict[str, float]]) -> str:
    """Render a clean Markdown comparison table."""
    lines = [
        "| Pipeline | Keyword_Hit@5 | MRR@5 | Answer_Accuracy | Faithfulness | Avg_Latency_s |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, metrics in summary.items():
        lines.append(
            f"| {name} | {metrics['Keyword_Hit@5']:.1%} | {metrics['MRR@5']:.3f} | "
            f"{metrics['Answer_Accuracy']:.1%} | {metrics['Faithfulness']:.1%} | "
            f"{metrics['Avg_Latency_s']:.2f}s |"
        )
    return "\n".join(lines)


def run_benchmark() -> None:
    with DATASET_PATH.open("r", encoding="utf-8") as f:
        dataset: list[dict[str, Any]] = json.load(f)

    pipelines = {
        "V1_Naive_Dense": run_v1_naive_dense,
        "V2_Hybrid_Rerank": run_v2_hybrid_rerank,
        "V3_Agentic_RAG": run_v3_agentic_rag,
    }

    per_pipeline_records: dict[str, list[dict[str, Any]]] = {name: [] for name in pipelines}
    summary: dict[str, dict[str, float]] = {}

    total_q = len(dataset)
    for name, runner in pipelines.items():
        print(f"\n=== Running {name} ({total_q} questions) ===")
        hits: list[float] = []
        mrrs: list[float] = []
        correct_list: list[bool] = []
        faithful_list: list[bool] = []
        latencies: list[float] = []

        for idx, item in enumerate(dataset, start=1):
            qid = item["id"]
            qtype = item["question_type"]
            print(f"[{idx}/{total_q}] {qid} ({qtype})...", flush=True)

            out = runner(item["question"])
            verdict = judge_answer(item, out["answer"], out["context_items"])

            hit = None
            mrr = None
            if qtype in DOC_QUESTION_TYPES:
                hit, mrr = compute_keyword_hit_and_mrr(out["chunks"], item["expected_keywords"])
                hits.append(hit)
                mrrs.append(mrr)

            correct_list.append(verdict.correct)
            faithful_list.append(verdict.faithful)
            latencies.append(out["latency_s"])

            per_pipeline_records[name].append(
                {
                    "id": qid,
                    "question_type": qtype,
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "answer": out["answer"],
                    "latency_s": round(out["latency_s"], 3),
                    "keyword_hit_at_5": hit,
                    "mrr_at_5": mrr,
                    "correct": verdict.correct,
                    "faithful": verdict.faithful,
                    "judge_reason": verdict.reason,
                }
            )

        summary[name] = {
            "Keyword_Hit@5": sum(hits) / len(hits) if hits else 0.0,
            "MRR@5": sum(mrrs) / len(mrrs) if mrrs else 0.0,
            "Answer_Accuracy": sum(correct_list) / len(correct_list),
            "Faithfulness": sum(faithful_list) / len(faithful_list),
            "Avg_Latency_s": sum(latencies) / len(latencies),
        }

    RESULTS_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_JSON_PATH.open("w", encoding="utf-8") as f:
        json.dump(
            {"summary": summary, "details": per_pipeline_records},
            f,
            ensure_ascii=False,
            indent=2,
        )

    table_md = format_summary_table(summary)
    with SUMMARY_MD_PATH.open("w", encoding="utf-8") as f:
        f.write("# Agentic RAG Ablation Study\n\n" + table_md + "\n")

    print("\n=== Ablation Summary ===")
    print(table_md)


if __name__ == "__main__":
    try:
        run_benchmark()
    finally:
        try:
            get_client().flush()
        except Exception:
            pass
        close_retriever()
