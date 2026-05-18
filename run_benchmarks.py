"""
Run all 4 A/B benchmarks. Execute after the baseline eval snapshot exists.
Usage: python run_benchmarks.py --baseline snapshots/snap_BASELINE.json
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from code_eval_harness.eval.dataset import load_dataset
from code_eval_harness.eval.runner import run_eval
from code_eval_harness.eval.snapshot import save_snapshot, compare
from code_eval_harness.eval.report import render_results_table, render_regression_report
from code_eval_harness.config import BENCHMARKS_DIR

DATASET = ROOT / "src/code_eval_harness/eval/golden_dataset.jsonl"


def _mean(vals):
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _summarize(results):
    if not results:
        return {}
    return {
        "n": len(results),
        "file_overlap": _mean([r.deterministic.file_overlap for r in results]),
        "line_overlap": _mean([r.deterministic.line_overlap for r in results]),
        "faithfulness": _mean([r.model_graded.faithfulness for r in results]),
        "context_precision": _mean([r.model_graded.context_precision for r in results]),
        "answer_relevance": _mean([r.model_graded.answer_relevance for r in results]),
        "keep_rate": _mean([float(r.keep_rate.would_accept) for r in results]),
        "mean_latency_ms": _mean([r.latency_ms for r in results]),
        "mean_tokens": _mean([r.token_count for r in results]),
    }


def write_benchmark(name: str, label_a: str, label_b: str, results_a, results_b, variable: str):
    s_a = _summarize(results_a)
    s_b = _summarize(results_b)
    snap_a = save_snapshot(results_a)
    snap_b = save_snapshot(results_b)
    diffs = compare(snap_a, snap_b, threshold=0.05)

    lines = [
        f"# Benchmark: {name}\n",
        f"**Variable:** {variable}\n",
        f"**A:** {label_a}  **B:** {label_b}\n",
        "## Results\n",
        "| Metric | A | B | Delta |",
        "|--------|---|---|-------|",
    ]
    for metric in ["file_overlap", "line_overlap", "faithfulness", "context_precision", "answer_relevance", "keep_rate", "mean_latency_ms", "mean_tokens"]:
        a_val = s_a.get(metric, 0)
        b_val = s_b.get(metric, 0)
        delta = b_val - a_val
        arrow = "⬆" if delta > 0 else ("⬇" if delta < 0 else "→")
        lines.append(f"| {metric} | {a_val} | {b_val} | {delta:+.3f} {arrow} |")

    lines.append("\n## Regression Report (threshold 0.05)\n")
    if diffs:
        lines.append("| Entry | Metric | A | B | Delta |")
        lines.append("|---|---|---|---|---|")
        for d in sorted(diffs, key=lambda x: x.delta):
            arrow = "⬆" if d.delta > 0 else "⬇"
            lines.append(f"| {d.entry_id} | {d.metric} | {d.old_val:.3f} | {d.new_val:.3f} | {d.delta:+.3f} {arrow} |")
    else:
        lines.append("No significant differences detected (threshold 0.05).")

    lines.append("\n## Qualitative Notes\n")
    lines.append("*Fill in after reviewing worst/best examples.*\n")

    out_path = BENCHMARKS_DIR / f"{name.replace(' ', '_').lower()}.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Written: {out_path}")
    return str(snap_a), str(snap_b)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmarks", nargs="+",
                        choices=["bm1", "bm2", "bm3", "bm4", "all"],
                        default=["all"])
    args = parser.parse_args()
    run_all = "all" in args.benchmarks

    entries = load_dataset(DATASET)
    print(f"Dataset: {len(entries)} entries")

    # BM1: Naive (fixed-window + dense-only) vs AST + hybrid
    if run_all or "bm1" in args.benchmarks:
        print("\n=== Benchmark 1: Naive vs Hybrid ===")
        print("Running A: naive chunking + dense-only...")
        results_a = run_eval(entries, mode="dense")
        print("Running B: AST chunks + hybrid...")
        results_b = run_eval(entries, mode="hybrid")
        write_benchmark(
            "01_naive_vs_hybrid",
            "Fixed-window 1024-tok + dense-only",
            "AST chunks + hybrid (BM25+dense+RRF)",
            results_a, results_b,
            "Retrieval architecture",
        )

    # BM2: Hybrid vs Hybrid + symbol graph
    if run_all or "bm2" in args.benchmarks:
        print("\n=== Benchmark 2: Hybrid vs Hybrid+Graph ===")
        print("Running A: hybrid...")
        results_a = run_eval(entries, mode="hybrid")
        print("Running B: hybrid + symbol graph...")
        results_b = run_eval(entries, mode="hybrid_graph")
        write_benchmark(
            "02_hybrid_vs_symbolgraph",
            "Hybrid (BM25+dense+RRF)",
            "Hybrid + symbol-graph rerank",
            results_a, results_b,
            "Symbol graph reranking",
        )

    # BM3: max_retries=0 vs max_retries=1
    if run_all or "bm3" in args.benchmarks:
        print("\n=== Benchmark 3: Retry off vs on ===")
        import code_eval_harness.agents.qa as qa_mod
        original_ask = qa_mod.ask

        def ask_no_retry(question, chunks, model=None):
            from code_eval_harness.config import LLM_MODEL
            import groq, instructor
            from code_eval_harness.config import GROQ_API_KEY
            from code_eval_harness.agents.schemas import Answer
            gc = groq.Groq(api_key=GROQ_API_KEY)
            client = instructor.from_groq(gc, mode=instructor.Mode.TOOLS)
            from code_eval_harness.agents.qa import _format_chunks, SYSTEM_PROMPT, _groq_call_with_backoff
            context = _format_chunks(chunks)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Retrieved chunks:\n\n{context}\n\nQuestion: {question}"},
            ]
            def _call():
                return client.chat.completions.create_with_completion(
                    model=model or LLM_MODEL, response_model=Answer,
                    messages=messages, max_retries=0, temperature=0,
                )
            answer, completion = _groq_call_with_backoff(_call)
            return answer, (completion.usage.total_tokens if completion.usage else 0)

        print("Running A: max_retries=0...")
        qa_mod.ask = ask_no_retry
        results_a = run_eval(entries, mode="hybrid")
        print("Running B: max_retries=1...")
        qa_mod.ask = original_ask
        results_b = run_eval(entries, mode="hybrid")
        write_benchmark(
            "03_retry_off_vs_on",
            "instructor max_retries=0",
            "instructor max_retries=1",
            results_a, results_b,
            "Structured-output retry",
        )

    # BM4: 70B vs 8B model
    if run_all or "bm4" in args.benchmarks:
        print("\n=== Benchmark 4: 70B vs 8B ===")
        from code_eval_harness.config import LLM_MODEL, LLM_MODEL_SMALL
        print(f"Running A: {LLM_MODEL}...")
        results_a = run_eval(entries, mode="hybrid", model=LLM_MODEL)
        print(f"Running B: {LLM_MODEL_SMALL}...")
        results_b = run_eval(entries, mode="hybrid", model=LLM_MODEL_SMALL)
        write_benchmark(
            "04_70b_vs_8b",
            f"{LLM_MODEL}",
            f"{LLM_MODEL_SMALL}",
            results_a, results_b,
            "Model size/cost",
        )

    print("\nAll benchmarks complete. Results in benchmarks/")
