from __future__ import annotations
import groq
import instructor
from code_eval_harness.agents.qa import _groq_call_with_backoff
from pydantic import BaseModel, Field, ConfigDict
from code_eval_harness.agents.schemas import Answer, ModelGradedScore
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.config import GROQ_API_KEY, LLM_MODEL


def _client():
    gc = groq.Groq(api_key=GROQ_API_KEY)
    return instructor.from_groq(gc, mode=instructor.Mode.TOOLS)


class _SingleScore(BaseModel):
    model_config = ConfigDict(extra="ignore")
    score: float = Field(..., ge=0, le=1)
    reasoning: str


def _score_one(client, prompt: str) -> _SingleScore:
    def _call():
        return client.chat.completions.create(
            model=LLM_MODEL,
            response_model=_SingleScore,
            messages=[{"role": "user", "content": prompt}],
            max_retries=1,
            temperature=0,
        )
    return _groq_call_with_backoff(_call)


def grade(answer: Answer, chunks: list[Chunk], question: str, entry_summary: str) -> ModelGradedScore:
    client = _client()
    chunk_texts = "\n\n".join(f"[{c.file_path}:{c.line_start}]\n{c.text[:500]}" for c in chunks[:5])
    citations_text = "\n".join(f"- {c.file_path}:{c.line_start}-{c.line_end}: {c.snippet[:200]}" for c in answer.code_citations)

    faithfulness_prompt = f"""Does the following answer's claim logically follow from the cited code chunks? Score 0-1.

Question: {question}
Claim: {answer.claim}
Citations:
{citations_text}
Retrieved chunks:
{chunk_texts}

Score 1 = claim fully supported by citations. Score 0 = claim contradicts or is unsupported by citations."""

    precision_prompt = f"""Are the retrieved code chunks relevant to answering the question? Score 0-1.

Question: {question}
Retrieved chunks:
{chunk_texts}

Score 1 = all chunks are highly relevant. Score 0 = chunks are irrelevant."""

    relevance_prompt = f"""Does this answer actually address the question asked? Score 0-1.

Question: {question}
Answer: {answer.claim}
Expected coverage: {entry_summary}

Score 1 = answer fully addresses question. Score 0 = answer is off-topic."""

    f_score = _score_one(client, faithfulness_prompt)
    p_score = _score_one(client, precision_prompt)
    r_score = _score_one(client, relevance_prompt)

    return ModelGradedScore(
        faithfulness=round(f_score.score, 4),
        context_precision=round(p_score.score, 4),
        answer_relevance=round(r_score.score, 4),
        reasoning=f"F:{f_score.reasoning[:100]} | P:{p_score.reasoning[:100]} | R:{r_score.reasoning[:100]}",
    )
