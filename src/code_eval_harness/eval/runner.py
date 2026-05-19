from __future__ import annotations
import time
from rich.progress import track
from code_eval_harness.config import LLM_PROVIDER, LLM_MODEL
from code_eval_harness.agents.schemas import GoldenEntry, EvalResult
from code_eval_harness.agents import qa
from code_eval_harness.eval.graders import deterministic, model_graded, keep_rate
from code_eval_harness.retrieve import hybrid as hybrid_mod

# Sleep after qa.ask only for cloud providers with rate limits
_INTER_CALL_SLEEP = 4.0 if LLM_PROVIDER == "gemini" else 0.0


def run_eval(entries: list[GoldenEntry], mode: str = "hybrid", model: str | None = None) -> list[EvalResult]:
    results = []
    failed: list[str] = []

    for entry in track(entries, description="Running eval"):
        t0 = time.time()
        try:
            if mode == "hybrid_graph":
                chunks = hybrid_mod.search_with_graph(entry.question, entry.repo, top_k=10)
            elif mode == "hybrid":
                chunks = hybrid_mod.search(entry.question, entry.repo, top_k=10)
            elif mode == "dense":
                from code_eval_harness.retrieve import dense as dense_mod
                chunks = dense_mod.search(entry.question, entry.repo, top_k=10)
            else:
                from code_eval_harness.retrieve import bm25 as bm25_mod
                chunks = bm25_mod.search(entry.question, entry.repo, top_k=10)

            # Cap chunks to avoid context window overflow
            chunks = chunks[:6]

            answer, token_count = qa.ask(entry.question, chunks, model=model or LLM_MODEL)
            latency_ms = int((time.time() - t0) * 1000)

            # Sleep after API call to stay within rate limits
            if _INTER_CALL_SLEEP:
                time.sleep(_INTER_CALL_SLEEP)

            # Graders are local (no API calls)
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
            print(f"\n[WARN] {entry.id} failed: {e}")
            failed.append(entry.id)

    if failed:
        print(f"\n[SUMMARY] {len(failed)}/{len(entries)} entries failed: {', '.join(failed)}")
        print(f"[SUMMARY] Metrics over {len(results)}/{len(entries)} successful entries.\n")
    return results
