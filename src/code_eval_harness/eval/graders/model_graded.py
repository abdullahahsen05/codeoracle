from __future__ import annotations
import math
from functools import lru_cache
import numpy as np
from code_eval_harness.agents.schemas import Answer, ModelGradedScore
from code_eval_harness.ingest.chunker import Chunk


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)


def _sigmoid(x: float) -> float:
    # ms-marco scores are roughly -10 to +10; map to (0, 1)
    return round(max(0.0, min(1.0, 1 / (1 + math.exp(-x / 5)))), 4)


def grade(answer: Answer, chunks: list[Chunk], question: str, entry_summary: str) -> ModelGradedScore:
    model = _cross_encoder()
    claim = answer.claim[:400]
    chunk_texts = [c.text[:400] for c in chunks[:5] if c.text.strip()]

    if chunk_texts:
        faith_raw = model.predict([(claim, ct) for ct in chunk_texts])
        faithfulness = _sigmoid(float(np.mean(faith_raw)))

        prec_raw = model.predict([(question, ct) for ct in chunk_texts])
        context_precision = _sigmoid(float(np.mean(prec_raw)))
    else:
        faithfulness = 0.0
        context_precision = 0.0

    rel_raw = model.predict([(question, claim)])
    answer_relevance = _sigmoid(float(np.atleast_1d(rel_raw)[0]))

    return ModelGradedScore(
        faithfulness=faithfulness,
        context_precision=context_precision,
        answer_relevance=answer_relevance,
        reasoning=f"Cross-encoder ms-marco — F:{faithfulness} P:{context_precision} R:{answer_relevance}",
    )
