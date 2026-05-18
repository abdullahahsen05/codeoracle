from __future__ import annotations
import time
from rich.progress import track
from code_eval_harness.agents.schemas import GoldenEntry, EvalResult
from code_eval_harness.agents import qa
from code_eval_harness.eval.graders import deterministic, model_graded, keep_rate
from code_eval_harness.retrieve import hybrid as hybrid_mod


def run_eval(entries: list[GoldenEntry], mode: str = "hybrid") -> list[EvalResult]:
    results = []
    for entry in track(entries, description="Running eval"):
        t0 = time.time()
        try:
            if mode in ("hybrid", "hybrid_graph"):
                chunks = hybrid_mod.search(entry.question, entry.repo, top_k=10)
            else:
                from code_eval_harness.retrieve import bm25 as bm25_mod
                chunks = bm25_mod.search(entry.question, entry.repo, top_k=10)

            answer, token_count = qa.ask(entry.question, chunks)
            latency_ms = int((time.time() - t0) * 1000)

            det = deterministic.grade(answer, entry)
            mg = model_graded.grade(answer, chunks, entry.question, entry.expected_claim_summary)
            kr = keep_rate.grade(answer, entry.question)

            results.append(EvalResult(
                entry_id=entry.id,
                question=entry.question,
                predicted_answer=answer,
                deterministic=det,
                model_graded=mg,
                keep_rate=kr,
                latency_ms=latency_ms,
                token_count=token_count,
            ))
        except Exception as e:
            print(f"[WARN] {entry.id} failed: {e}")
    return results
