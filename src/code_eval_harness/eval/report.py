from __future__ import annotations
from code_eval_harness.agents.schemas import EvalResult
from code_eval_harness.eval.snapshot import MetricDiff


def render_results_table(results: list[EvalResult]) -> str:
    if not results:
        return "No results."

    def mean(vals):
        return sum(vals) / len(vals) if vals else 0.0

    file_overlaps = [r.deterministic.file_overlap for r in results]
    line_overlaps = [r.deterministic.line_overlap for r in results]
    citation_ok = [r.deterministic.citation_count_ok for r in results]
    faithfulness = [r.model_graded.faithfulness for r in results]
    precision = [r.model_graded.context_precision for r in results]
    relevance = [r.model_graded.answer_relevance for r in results]
    keep_rates = [r.keep_rate.would_accept for r in results]
    latencies = [r.latency_ms for r in results]

    lines = [
        "## Eval Results\n",
        f"**Questions evaluated:** {len(results)}\n",
        "| Metric | Mean |",
        "|--------|------|",
        f"| File Overlap (Jaccard) | {mean(file_overlaps):.3f} |",
        f"| Line Overlap (IoU) | {mean(line_overlaps):.3f} |",
        f"| Citation Count OK | {sum(citation_ok)}/{len(citation_ok)} |",
        f"| Faithfulness | {mean(faithfulness):.3f} |",
        f"| Context Precision | {mean(precision):.3f} |",
        f"| Answer Relevance | {mean(relevance):.3f} |",
        f"| Keep Rate | {sum(keep_rates)}/{len(keep_rates)} ({mean([float(k) for k in keep_rates]):.1%}) |",
        f"| Mean Latency (ms) | {mean(latencies):.0f} |",
        "",
    ]

    # worst 5 by faithfulness
    worst5 = sorted(results, key=lambda r: r.model_graded.faithfulness)[:5]
    lines.append("### Worst 5 (by faithfulness)\n")
    lines.append("| ID | Question | Faithfulness | File Overlap |")
    lines.append("|---|---|---|---|")
    for r in worst5:
        q = r.question[:60].replace("|", "\\|")
        lines.append(f"| {r.entry_id} | {q} | {r.model_graded.faithfulness:.3f} | {r.deterministic.file_overlap:.3f} |")

    return "\n".join(lines)


def render_regression_report(diffs: list[MetricDiff], snap_a: str, snap_b: str) -> str:
    lines = [
        f"## Regression Report\n",
        f"**A:** {snap_a}  **B:** {snap_b}\n",
        f"**Changed metrics (threshold >= 0.1):** {len(diffs)}\n",
    ]
    if not diffs:
        lines.append("No significant regressions detected.")
        return "\n".join(lines)
    lines.append("| Entry | Metric | Old | New | Delta |")
    lines.append("|---|---|---|---|---|")
    for d in sorted(diffs, key=lambda x: x.delta):
        arrow = "^" if d.delta > 0 else "v"
        lines.append(f"| {d.entry_id} | {d.metric} | {d.old_val:.3f} | {d.new_val:.3f} | {d.delta:+.3f} {arrow} |")
    return "\n".join(lines)
