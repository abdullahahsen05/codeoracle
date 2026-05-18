from __future__ import annotations
import groq
import instructor
from code_eval_harness.agents.schemas import Answer, KeepRateScore
from code_eval_harness.agents.qa import _groq_call_with_backoff
from code_eval_harness.config import GROQ_API_KEY, LLM_MODEL


def _client():
    gc = groq.Groq(api_key=GROQ_API_KEY)
    return instructor.from_groq(gc, mode=instructor.Mode.TOOLS)


def grade(answer: Answer, question: str) -> KeepRateScore:
    client = _client()
    citations_text = "\n".join(
        f"- {c.file_path}:{c.line_start}-{c.line_end}: {c.snippet[:200]}"
        for c in answer.code_citations
    )
    prompt = f"""You are a senior software engineer doing a code review of an AI-generated answer.
Would you accept this answer as correct and useful? Answer yes or no, with a 1-sentence rationale.

Question: {question}
Answer: {answer.claim}
Confidence: {answer.confidence}
Citations:
{citations_text}
Reasoning: {answer.reasoning}"""

    def _call():
        return client.chat.completions.create(
            model=LLM_MODEL,
            response_model=KeepRateScore,
            messages=[{"role": "user", "content": prompt}],
            max_retries=1,
            temperature=0,
        )
    return _groq_call_with_backoff(_call)
