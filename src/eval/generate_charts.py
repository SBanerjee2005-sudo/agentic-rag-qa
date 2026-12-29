import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CHUNKS_PATH = Path("data/parsed/chunks.jsonl")
RESULTS_PATH = Path("data/eval/ablation_results.json")
CHARTS_DIR = Path("docs/charts")

BG_COLOR = "#0B0F19"
AX_COLOR = "#111827"
TEXT_COLOR = "#F3F4F6"
MUTED_COLOR = "#9CA3AF"
GRID_COLOR = "#1F2937"

EMERALD = "#10B981"
BLUE = "#3B82F6"
PURPLE = "#A855F7"

PIPELINE_ORDER = ["V1_Naive_Dense", "V2_Hybrid_Rerank", "V3_Agentic_RAG"]
PIPELINE_LABELS = {
    "V1_Naive_Dense": "V1 Naive Dense",
    "V2_Hybrid_Rerank": "V2 Hybrid + Rerank",
    "V3_Agentic_RAG": "V3 Agentic RAG",
}
PIPELINE_COLORS = {
    "V1_Naive_Dense": PURPLE,
    "V2_Hybrid_Rerank": BLUE,
    "V3_Agentic_RAG": EMERALD,
}
QUESTION_TYPES = ["factual", "table_lookup", "multi_hop", "unanswerable", "web_search"]


def _apply_dark_style(ax: plt.Axes) -> None:
    ax.set_facecolor(AX_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=10)
    for spine in ax.spines.values():
        spine.set_color(GRID_COLOR)
    ax.grid(axis="y", color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def plot_ablation_comparison(
    summary: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Export grouped bar chart comparing V1, V2, and V3 across 4 core metrics."""
    metrics = [
        ("Keyword_Hit@5", "Keyword Hit@5"),
        ("MRR@5", "MRR@5 (scaled %)"),
        ("Answer_Accuracy", "Answer Accuracy"),
        ("Faithfulness", "Faithfulness"),
    ]

    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 6), facecolor=BG_COLOR)
    _apply_dark_style(ax)

    for idx, pipeline in enumerate(PIPELINE_ORDER):
        vals = [summary[pipeline][m_key] * 100.0 for m_key, _ in metrics]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=PIPELINE_LABELS[pipeline],
            color=PIPELINE_COLORS[pipeline],
            edgecolor=BG_COLOR,
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{val:.1f}%",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=9,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in metrics], color=TEXT_COLOR, fontsize=11)
    ax.set_ylabel("Score (%)", color=TEXT_COLOR, fontsize=11)
    ax.set_ylim(0, 112)
    ax.set_title(
        "RAG Pipeline Ablation Comparison (20-Question Golden Dataset)",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    legend = ax.legend(frameon=True, facecolor=AX_COLOR, edgecolor=GRID_COLOR, fontsize=10)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)


def plot_accuracy_by_question_type(
    details: dict[str, list[dict[str, Any]]],
    out_path: Path,
) -> None:
    """Export grouped bar chart of Answer_Accuracy (%) by question_type."""
    x = np.arange(len(QUESTION_TYPES))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6), facecolor=BG_COLOR)
    _apply_dark_style(ax)

    for idx, pipeline in enumerate(PIPELINE_ORDER):
        grouped: dict[str, list[bool]] = defaultdict(list)
        for rec in details[pipeline]:
            grouped[rec["question_type"]].append(bool(rec["correct"]))

        vals = [
            (sum(grouped[qt]) / len(grouped[qt]) * 100.0) if grouped[qt] else 0.0
            for qt in QUESTION_TYPES
        ]
        offset = (idx - 1) * width
        bars = ax.bar(
            x + offset,
            vals,
            width,
            label=PIPELINE_LABELS[pipeline],
            color=PIPELINE_COLORS[pipeline],
            edgecolor=BG_COLOR,
            linewidth=0.8,
        )
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{val:.0f}%",
                ha="center",
                va="bottom",
                color=TEXT_COLOR,
                fontsize=8.5,
                fontweight="bold",
            )

    ax.set_xticks(x)
    ax.set_xticklabels(
        [qt.replace("_", " ").title() for qt in QUESTION_TYPES],
        color=TEXT_COLOR,
        fontsize=11,
    )
    ax.set_ylabel("Answer Accuracy (%)", color=TEXT_COLOR, fontsize=11)
    ax.set_ylim(0, 114)
    ax.set_title(
        "Answer Accuracy by Question Type Across Pipelines",
        color=TEXT_COLOR,
        fontsize=14,
        fontweight="bold",
        pad=14,
    )
    legend = ax.legend(frameon=True, facecolor=AX_COLOR, edgecolor=GRID_COLOR, fontsize=10)
    for text in legend.get_texts():
        text.set_color(TEXT_COLOR)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)


def plot_chunk_and_latency_eda(
    chunks: list[dict[str, Any]],
    summary: dict[str, dict[str, float]],
    out_path: Path,
) -> None:
    """Export 1x2 figure: chunk token histogram (left) and accuracy vs latency (right)."""
    fig, (ax_hist, ax_lat) = plt.subplots(1, 2, figsize=(13, 5.5), facecolor=BG_COLOR)

    # Left: Token-length histogram (Prose vs Table)
    _apply_dark_style(ax_hist)
    prose_tokens = [c["token_count"] for c in chunks if not c.get("has_table")]
    table_tokens = [c["token_count"] for c in chunks if c.get("has_table")]
    all_tokens = prose_tokens + table_tokens
    mean_tokens = float(np.mean(all_tokens)) if all_tokens else 0.0

    bins = np.linspace(0, max(all_tokens, default=650) + 20, 24)
    ax_hist.hist(
        prose_tokens,
        bins=bins,
        alpha=0.75,
        color=BLUE,
        label=f"Prose Chunks (n={len(prose_tokens)})",
        edgecolor=BG_COLOR,
    )
    ax_hist.hist(
        table_tokens,
        bins=bins,
        alpha=0.82,
        color=EMERALD,
        label=f"Table Chunks (n={len(table_tokens)})",
        edgecolor=BG_COLOR,
    )
    ax_hist.axvline(
        mean_tokens,
        color=PURPLE,
        linestyle="--",
        linewidth=2.0,
        label=f"Mean ({mean_tokens:.1f} tokens)",
    )
    ax_hist.set_xlabel("Token Count (cl100k_base)", color=TEXT_COLOR, fontsize=11)
    ax_hist.set_ylabel("Chunk Count", color=TEXT_COLOR, fontsize=11)
    ax_hist.set_title(
        "Chunk Token Distribution (Prose vs. Table)",
        color=TEXT_COLOR,
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )
    leg1 = ax_hist.legend(frameon=True, facecolor=AX_COLOR, edgecolor=GRID_COLOR, fontsize=9)
    for text in leg1.get_texts():
        text.set_color(TEXT_COLOR)

    # Right: Accuracy vs Avg Latency scatter
    _apply_dark_style(ax_lat)
    ax_lat.grid(axis="both", color=GRID_COLOR, linestyle="--", linewidth=0.8, alpha=0.8)

    for pipeline in PIPELINE_ORDER:
        lat = summary[pipeline]["Avg_Latency_s"]
        acc = summary[pipeline]["Answer_Accuracy"] * 100.0
        ax_lat.scatter(
            lat,
            acc,
            s=220,
            color=PIPELINE_COLORS[pipeline],
            edgecolors=TEXT_COLOR,
            linewidth=1.2,
            zorder=4,
            label=PIPELINE_LABELS[pipeline],
        )
        offset_y = 4.0 if pipeline != "V2_Hybrid_Rerank" else -7.5
        ax_lat.annotate(
            f"{PIPELINE_LABELS[pipeline]}\n({lat:.2f}s, {acc:.0f}%)",
            xy=(lat, acc),
            xytext=(0, offset_y * 2),
            textcoords="offset points",
            ha="center",
            color=TEXT_COLOR,
            fontsize=9.5,
            fontweight="bold",
        )

    ax_lat.set_xlabel("Average Latency (seconds)", color=TEXT_COLOR, fontsize=11)
    ax_lat.set_ylabel("Answer Accuracy (%)", color=TEXT_COLOR, fontsize=11)
    ax_lat.set_xlim(2.0, 14.5)
    ax_lat.set_ylim(30, 102)
    ax_lat.set_title(
        "Accuracy vs. End-to-End Latency Trade-off",
        color=TEXT_COLOR,
        fontsize=12.5,
        fontweight="bold",
        pad=10,
    )

    fig.tight_layout(pad=2.0)
    fig.savefig(out_path, dpi=300, facecolor=BG_COLOR, bbox_inches="tight")
    plt.close(fig)


def generate_all_charts(
    chunks_path: Path = CHUNKS_PATH,
    results_path: Path = RESULTS_PATH,
    charts_dir: Path = CHARTS_DIR,
) -> list[Path]:
    """Load corpus chunks and ablation results, and export all 3 charts."""
    charts_dir.mkdir(parents=True, exist_ok=True)

    chunks = [
        json.loads(line)
        for line in chunks_path.open("r", encoding="utf-8")
        if line.strip()
    ]
    with results_path.open("r", encoding="utf-8") as f:
        results = json.load(f)

    summary = results["summary"]
    details = results["details"]

    out_files = [
        charts_dir / "ablation_comparison.png",
        charts_dir / "accuracy_by_question_type.png",
        charts_dir / "chunk_and_latency_eda.png",
    ]

    plot_ablation_comparison(summary, out_files[0])
    plot_accuracy_by_question_type(details, out_files[1])
    plot_chunk_and_latency_eda(chunks, summary, out_files[2])

    for path in out_files:
        print(f"Saved chart: {path}")

    return out_files


if __name__ == "__main__":
    generate_all_charts()
