"""Offline evaluation script generating metrics JSON and matplotlib plots in evaluation_results/plots/."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings, load_video_catalog
from src.language.detector import ArabicLanguageGuard
from src.recommendations.video_matcher import VideoRecommendationStateMachine
from src.retrieval.hybrid_retriever import FusedChildCandidate, HybridRRFRetriever
from src.retrieval.reranker import LocalBGEReranker
from src.schemas.state import VideoSessionState
from src.storage.bm25_store import BM25ChildStore
from src.storage.chroma_store import ChromaChildStore, build_local_bge_m3_embeddings


def _recall_at_k(ranked_parents: list[str], expected: set[str], k: int) -> float:
    return 1.0 if any(pid in expected for pid in ranked_parents[:k]) else 0.0


def _mrr_at_k(ranked_parents: list[str], expected: set[str], k: int) -> float:
    for idx, pid in enumerate(ranked_parents[:k], start=1):
        if pid in expected:
            return 1.0 / idx
    return 0.0


def _ndcg_at_k(ranked_parents: list[str], expected: set[str], k: int) -> float:
    dcg = 0.0
    for idx, pid in enumerate(ranked_parents[:k], start=1):
        if pid in expected:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(expected), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return (dcg / idcg) if idcg > 0 else 0.0


def _unique_parent_order(candidates: list[tuple[Any, float]] | list[FusedChildCandidate]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for item in candidates:
        if isinstance(item, FusedChildCandidate):
            pid = item.parent_id
        else:
            pid = item[0].metadata["parent_id"]
        if pid not in seen:
            seen.add(pid)
            ordered.append(pid)
    return ordered


def main() -> None:
    settings = get_settings()
    eval_data = json.loads((PROJECT_ROOT / "tests" / "eval_dataset.json").read_text(encoding="utf-8"))

    out_dir = PROJECT_ROOT / "evaluation_results"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    emb_path = settings.resolve_path(settings.embedding_model_path)
    embeddings = build_local_bge_m3_embeddings(
        model_path=emb_path,
        device_cfg=settings.model_device,
        dtype_cfg=settings.model_dtype,
    )
    chroma_store = ChromaChildStore(
        persist_dir=settings.resolve_path(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection_name,
        embeddings=embeddings,
    )
    bm25_store = BM25ChildStore(settings.resolve_path(settings.bm25_index_path))
    bm25_store.load()
    hybrid = HybridRRFRetriever(
        chroma_store=chroma_store,
        bm25_store=bm25_store,
        dense_top_k=settings.dense_top_k,
        bm25_top_k=settings.bm25_top_k,
        rrf_k=settings.rrf_k,
    )
    reranker = LocalBGEReranker(
        model_path=settings.resolve_path(settings.reranker_model_path),
        max_length=settings.rerank_max_length,
        device_cfg=settings.model_device,
        dtype_cfg=settings.model_dtype,
    )

    # 1. Retrieval Benchmark (Dense vs BM25 vs Hybrid RRF vs Hybrid + BGE-Reranker-v2-M3)
    methods = ["Dense (BGE-M3)", "BM25", "Hybrid RRF", "Hybrid + Reranker"]
    metrics_acc: dict[str, dict[str, list[float]]] = {
        m: {"recall@5": [], "recall@8": [], "mrr@5": [], "ndcg@5": []} for m in methods
    }
    latencies_ms: dict[str, list[float]] = {"dense": [], "bm25": [], "rrf": [], "rerank": []}
    in_book_top_scores: list[float] = []

    for case in eval_data["retrieval_queries"]:
        q = case["query"]
        expected = set(case["expected_parent_ids"])

        t0 = time.perf_counter()
        dense_hits = hybrid.retrieve_dense(q, k=settings.dense_top_k)
        latencies_ms["dense"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        bm25_hits = hybrid.retrieve_bm25(q, k=settings.bm25_top_k)
        latencies_ms["bm25"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        fused = hybrid.fuse_rrf(dense_hits, bm25_hits, top_n=settings.rerank_candidates)
        latencies_ms["rrf"].append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        reranked = reranker.rerank(q, fused, top_k=settings.rerank_top_children)
        latencies_ms["rerank"].append((time.perf_counter() - t0) * 1000)

        if reranked and reranked[0].rerank_score is not None:
            in_book_top_scores.append(float(reranked[0].rerank_score))

        rankings = {
            "Dense (BGE-M3)": _unique_parent_order(dense_hits),
            "BM25": _unique_parent_order(bm25_hits),
            "Hybrid RRF": _unique_parent_order(fused),
            "Hybrid + Reranker": _unique_parent_order(reranked),
        }
        for m, ranked in rankings.items():
            metrics_acc[m]["recall@5"].append(_recall_at_k(ranked, expected, 5))
            metrics_acc[m]["recall@8"].append(_recall_at_k(ranked, expected, 8))
            metrics_acc[m]["mrr@5"].append(_mrr_at_k(ranked, expected, 5))
            metrics_acc[m]["ndcg@5"].append(_ndcg_at_k(ranked, expected, 5))

    summary_retrieval = {
        m: {k: round(float(np.mean(v)), 4) for k, v in vals.items()}
        for m, vals in metrics_acc.items()
    }

    # 2. Out-of-book Aqeedah hard-negative stress test using DataSet/Testing sys parquet
    parquet_path = PROJECT_ROOT / "DataSet" / "Testing sys" / "train-00000-of-00001.parquet"
    hard_neg_scores: list[float] = []
    if parquet_path.exists():
        df = pd.read_parquet(parquet_path, columns=["content", "meta"])
        # Sample paragraphs on non-Tawhid Aqeedah topics (e.g., القدر، الرؤية، الصحابة، الشفاعة العامة)
        mask = df["content"].str.contains("القدر|الصحابة|الخلافة|الرؤية|عذاب القبر|الصراط|الميزان", na=False)
        sampled = df[mask].head(25)
        for _, row in sampled.iterrows():
            snippet = str(row["content"])[:220].strip()
            probe_q = f"ما حكم وتفصيل هذه المسألة: {snippet}"
            fused_hn = hybrid.retrieve(probe_q, top_n=settings.rerank_candidates)
            rr_hn = reranker.rerank(probe_q, fused_hn, top_k=1)
            if rr_hn and rr_hn[0].rerank_score is not None:
                hard_neg_scores.append(float(rr_hn[0].rerank_score))

    # 3. Language Guard Evaluation
    lang_results = []
    for lc in eval_data["language_cases"]:
        res = ArabicLanguageGuard.validate(lc["query"])
        lang_results.append(res.is_valid_arabic == lc["expected_valid"])
    lang_accuracy = float(np.mean(lang_results))

    # 4. Video State Machine Evaluation (including 10-turn debate loop test)
    matcher = VideoRecommendationStateMachine(
        catalog=load_video_catalog(),
        debate_turn_threshold=settings.debate_loop_turn_threshold,
        knowledge_limitation_threshold=settings.knowledge_limitation_score_threshold,
    )
    vid_passes = 0
    for vc in eval_data["video_policy_cases"]:
        vs = VideoSessionState()
        out = matcher.evaluate(
            query=vc["query"],
            status=vc["status"],
            video_state=vs,
            dominant_section_id=vc["sec"],
            top_reranker_score=vc["score"],
        )
        got_vid = out[0].video_id if out else None
        got_trig = out[0].trigger_reason if out else None
        if got_vid == vc["expected_video"] and got_trig == vc["expected_trigger"]:
            vid_passes += 1

    # Also test 10-turn debate loop + topic-shift reset as one extra case
    vs_loop = VideoSessionState()
    for i in range(1, 10):
        matcher.evaluate(query=f"سؤال عن الشروط {i}", status="answered", video_state=vs_loop, dominant_section_id="SEC_03")
    loop_out = matcher.evaluate(query="برضو مش فاهم الشروط السبعة", status="answered", video_state=vs_loop, dominant_section_id="SEC_03")
    loop_ok = len(loop_out) == 1 and loop_out[0].trigger_reason == "debate_loop_10_turns"
    video_accuracy = (vid_passes + (1 if loop_ok else 0)) / (len(eval_data["video_policy_cases"]) + 1)

    vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0

    report = {
        "num_retrieval_queries": len(eval_data["retrieval_queries"]),
        "num_hard_negative_aqeedah_probes": len(hard_neg_scores),
        "retrieval_metrics": summary_retrieval,
        "latency_ms_mean": {k: round(float(np.mean(v)), 2) for k, v in latencies_ms.items()},
        "in_book_reranker_score_mean": round(float(np.mean(in_book_top_scores)), 4) if in_book_top_scores else 0.0,
        "hard_neg_reranker_score_mean": round(float(np.mean(hard_neg_scores)), 4) if hard_neg_scores else 0.0,
        "language_guard_accuracy": round(lang_accuracy, 4),
        "video_state_machine_accuracy": round(video_accuracy, 4),
        "peak_gpu_vram_mb": vram_mb,
    }
    (out_dir / "metrics_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Generate Plots into evaluation_results/plots/ ----
    plt.style.use("seaborn-v0_8-whitegrid")

    # Plot 1: Retrieval Metrics Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=180)
    metric_keys = ["recall@5", "recall@8", "mrr@5", "ndcg@5"]
    metric_labels = ["Recall@5", "Recall@8", "MRR@5", "nDCG@5"]
    x = np.arange(len(metric_keys))
    width = 0.19
    colors = ["#4c72b0", "#dd8452", "#55a868", "#0f3d3e"]
    for i, m in enumerate(methods):
        vals = [summary_retrieval[m][k] for k in metric_keys]
        bars = ax.bar(x + (i - 1.5) * width, vals, width, label=m, color=colors[i])
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Score", fontsize=10, fontweight="bold")
    ax.set_title("Retrieval Pipeline Comparison (BOOK_TAWHID Gold Set)", fontsize=12, fontweight="bold", pad=28)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=4, frameon=True)
    fig.tight_layout()
    fig.savefig(plots_dir / "retrieval_metrics_comparison.png")
    plt.close(fig)

    # Plot 2: Latency Breakdown
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=180)
    stages = ["Dense (BGE-M3)", "BM25", "RRF Fusion", "BGE-Reranker-v2-M3"]
    stage_vals = [report["latency_ms_mean"]["dense"], report["latency_ms_mean"]["bm25"], report["latency_ms_mean"]["rrf"], report["latency_ms_mean"]["rerank"]]
    bars = ax.barh(stages, stage_vals, color=["#185a5c", "#4c72b0", "#55a868", "#c9961a"])
    for bar, val in zip(bars, stage_vals):
        ax.text(val + 1.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f} ms", va="center", fontsize=9)
    ax.set_xlabel("Mean Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title(f"Local Retrieval & Reranking Latency (Peak VRAM: {vram_mb:.0f} MB)", fontsize=12, fontweight="bold")
    ax.set_xlim(0, max(stage_vals) * 1.25 + 10)
    fig.tight_layout()
    fig.savefig(plots_dir / "latency_breakdown.png")
    plt.close(fig)

    # Plot 3: Reranker Score Distribution (In-Book vs Aqeedah Hard-Negatives)
    fig, ax = plt.subplots(figsize=(8.5, 5), dpi=180)
    if in_book_top_scores:
        ax.hist(in_book_top_scores, bins=12, range=(0, 1), alpha=0.72, label="In-Book Gold Queries", color="#185a5c", edgecolor="white")
    if hard_neg_scores:
        ax.hist(hard_neg_scores, bins=12, range=(0, 1), alpha=0.65, label="Out-of-Book Aqeedah Probes (Testing sys)", color="#c44e52", edgecolor="white")
    ax.axvline(settings.knowledge_limitation_score_threshold, color="#222222", linestyle="--", linewidth=1.6, label=f"Limitation Threshold ({settings.knowledge_limitation_score_threshold})")
    ax.set_xlabel("BGE-Reranker-v2-M3 Sigmoid Confidence", fontsize=10, fontweight="bold")
    ax.set_ylabel("Query Count", fontsize=10, fontweight="bold")
    ax.set_title("Reranker Confidence Separation: In-Book vs. Hard-Negative Aqeedah Probes", fontsize=11.5, fontweight="bold")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "reranker_score_distribution.png")
    plt.close(fig)

    # Plot 4: Language Policy & Video State Machine Accuracy
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=180)
    policy_names = ["Arabic Language Guard\n(Pure + Mixed + EN Reject)", "Video State Machine\n(3 Triggers + Guardrails)"]
    policy_scores = [lang_accuracy * 100.0, video_accuracy * 100.0]
    bars = ax.bar(policy_names, policy_scores, width=0.45, color=["#0f3d3e", "#2b5b9e"])
    for bar, val in zip(bars, policy_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax.set_ylim(0, 112)
    ax.set_ylabel("Pass Rate (%)", fontsize=10, fontweight="bold")
    ax.set_title("Policy & Deterministic State Machine Validation", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(plots_dir / "language_and_video_policy_eval.png")
    plt.close(fig)

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved evaluation plots to: {plots_dir}")


if __name__ == "__main__":
    main()
