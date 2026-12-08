"""Live end-to-end validation & latency benchmark across all Section 9 scenarios."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.app.container import AppContainer
from src.app.orchestrator import ChatOrchestrator
from ui.components import render_bidi_markdown_html

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


SCENARIO_LABELS = [
    "Q1: Identity (AR)",
    "Q2: Meaning (AR)",
    "Q3: Conditions (AR)",
    "Q4: Pillars (AR)",
    "Q5: Tawheed (EN)",
    "Q6: Python OOD (EN)",
    "Q7: ML OOD (EN)",
    "Q8: Email OOD (EN)",
    "Q9: Virtues (EN)",
    "Q10: Weather OOD (AR)",
]


def save_latency_plot(results: list[dict], plot_path: Path) -> None:
    """Save horizontal bar chart of live end-to-end latencies across scenarios."""
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    labels = [
        SCENARIO_LABELS[i] if i < len(SCENARIO_LABELS) else f"Q{i + 1}"
        for i in range(len(results))
    ]
    latencies = [float(item["latency_ms"].get("total_ms", 0.0)) for item in results]
    statuses = [item["status"] for item in results]
    colors = [
        "#4c9aff" if st == "answered" else ("#f59e0b" if st == "out_of_domain" else "#ef4444")
        for st in statuses
    ]

    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=160)
    y_pos = list(range(len(results)))
    bars = ax.barh(y_pos, latencies, color=colors, height=0.62, edgecolor="#1e293b", linewidth=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.invert_yaxis()
    ax.set_xlabel("Total Turn Latency (ms)", fontsize=10, fontweight="bold")
    ax.set_title(
        "Live E2E Pipeline Latency (openai/gpt-oss-20b + zai-org/glm-5.3-flash)",
        fontsize=11.5,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    max_lat = max(latencies) if latencies else 1000.0
    ax.set_xlim(0, max_lat * 1.25)

    for bar, item, lat in zip(bars, results, latencies):
        vids = item.get("recommended_videos") or []
        suffix = f" [video: {vids[0]}]" if vids else ""
        ax.text(
            lat + max_lat * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{lat:.0f} ms ({item['lang']}){suffix}",
            va="center",
            fontsize=8.5,
        )

    legend_handles = [
        Patch(facecolor="#4c9aff", label="Answered (in-domain)"),
        Patch(facecolor="#f59e0b", label="Out-of-domain rejected"),
    ]
    if any(st not in ("answered", "out_of_domain") for st in statuses):
        legend_handles.append(Patch(facecolor="#ef4444", label="Error / Fallback"))
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=8.5)

    fig.tight_layout()
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    container = AppContainer.build(require_llms=True)
    init_s = round(time.perf_counter() - t0, 2)
    orch = ChatOrchestrator(container)

    queries = [
        "من أنت؟",
        "ما معنى لا إله إلا الله؟",
        "ما شروط لا إله إلا الله؟",
        "ما أركان التوحيد؟",
        "What is Tawheed?",
        "What is Python?",
        "Explain Machine Learning",
        "Write an email for me",
        "Explain the virtues of La ilaha illa Allah",
        "ما هو الطقس اليوم؟",
    ]

    results = []
    for idx, q in enumerate(queries):
        sid = f"live-test-{idx}"
        r = orch.handle_turn(sid, q)
        html_out = render_bidi_markdown_html(r.message_ar, lang=r.response_language)
        has_leak = ("PARENT_SEC_" in r.message_ar) or ("<thought>" in r.message_ar)
        results.append({
            "query": q,
            "status": r.status,
            "lang": r.response_language,
            "latency_ms": r.latency_ms,
            "recommended_videos": [v.video_id for v in r.recommended_resources],
            "has_leaked_id_or_thought": has_leak,
            "html_dir": 'dir="rtl"' if html_out.startswith('<div class="gem-prose" dir="rtl">') else 'dir="ltr"',
            "answer": r.message_ar,
            "error": r.error_detail_internal,
        })

    out_path = PROJECT_ROOT / "evaluation_results" / "live_e2e_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = {"container_init_s": init_s, "results": results}
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_path = PROJECT_ROOT / "evaluation_results" / "plots" / "live_e2e_latency.png"
    save_latency_plot(results, plot_path)

    print(f"Container init (incl. GPU warmup): {init_s} s")
    for item in results:
        total_ms = item["latency_ms"].get("total_ms", 0.0)
        preview = item["answer"].replace("\n", " ")[:95]
        vids = ",".join(item["recommended_videos"]) or "none"
        print(f"[{item['status']:14s} | {item['lang']} | {item['html_dir']} | {total_ms:7.1f} ms | vid={vids}] {item['query']} -> {preview}")


if __name__ == "__main__":
    main()
