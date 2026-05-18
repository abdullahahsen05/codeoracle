from __future__ import annotations
import time
import groq
import instructor
from code_eval_harness.agents.schemas import Answer
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.config import GROQ_API_KEY, LLM_MODEL


def _make_client(model: str = LLM_MODEL):
    gc = groq.Groq(api_key=GROQ_API_KEY)
    # TOOLS mode is more reliable across model sizes; JSON mode fails on 8B models
    return instructor.from_groq(gc, mode=instructor.Mode.TOOLS), model


SYSTEM_PROMPT = """You are an expert code assistant. Answer questions about a codebase using ONLY the retrieved code chunks provided.
Rules:
- Only cite files that appear in the retrieved chunks below — never invent file paths.
- Include verbatim code snippets from the chunks as citation snippets.
- Line numbers must match those in the chunk headers exactly.
- If the chunks don't contain enough information, set confidence to "low" and cite the closest relevant chunk.
- Do not reference external documentation or knowledge beyond what is in the chunks."""


def _format_chunks(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks):
        parts.append(
            f"[Chunk {i+1}] {c.file_path} lines {c.line_start}-{c.line_end} ({c.symbol_name})\n"
            f"```python\n{c.text}\n```"
        )
    return "\n\n".join(parts)


def _groq_call_with_backoff(fn, *args, max_wait: int = 300, **kwargs):
    """Call fn(*args, **kwargs), retrying with backoff on Groq 429 rate limits."""
    delay = 35
    while True:
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            msg = str(e)
            if "429" not in msg and "rate_limit" not in msg.lower() and "Rate limit" not in msg:
                raise
            # Parse wait time from error message if available
            import re
            m = re.search(r"try again in (\d+)m(\d+)", msg)
            if m:
                wait = int(m.group(1)) * 60 + int(m.group(2)) + 5
            else:
                wait = delay
                delay = min(delay * 2, max_wait)
            print(f"[rate limit] waiting {wait}s...")
            time.sleep(wait)


def ask(question: str, chunks: list[Chunk], model: str = LLM_MODEL) -> tuple[Answer, int]:
    client, model = _make_client(model)
    context = _format_chunks(chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Retrieved chunks:\n\n{context}\n\nQuestion: {question}"},
    ]

    def _call():
        return client.chat.completions.create_with_completion(
            model=model,
            response_model=Answer,
            messages=messages,
            max_retries=1,
            temperature=0,
        )

    answer, completion = _groq_call_with_backoff(_call)
    token_count = completion.usage.total_tokens if completion.usage else 0
    return answer, token_count
