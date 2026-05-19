from __future__ import annotations
import re
import time
from openai import OpenAI
from code_eval_harness.agents.schemas import Answer, Citation
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.config import (
    GROQ_API_KEY, GEMINI_API_KEY, GEMINI_BASE_URL,
    CEREBRAS_API_KEY, CEREBRAS_BASE_URL, OLLAMA_BASE_URL,
    LLM_PROVIDER, LLM_MODEL,
)

SYSTEM_PROMPT = """You are a code assistant. Answer questions using ONLY the provided code chunks.

Respond in EXACTLY this format (no JSON, no markdown, just these lines):
CLAIM: <one sentence direct answer>
CONFIDENCE: <high|medium|low>
REASONING: <2-3 sentences explaining how the code supports your answer>
FILE: <exact file path from chunk header>
LINES: <start>-<end>
SNIPPET: <short verbatim code excerpt>"""


def _make_raw_client() -> OpenAI:
    if LLM_PROVIDER == "ollama":
        return OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)
    elif LLM_PROVIDER == "cerebras":
        return OpenAI(api_key=CEREBRAS_API_KEY, base_url=CEREBRAS_BASE_URL)
    elif LLM_PROVIDER == "gemini":
        return OpenAI(api_key=GEMINI_API_KEY, base_url=GEMINI_BASE_URL)
    else:
        from openai import OpenAI as _OAI
        return _OAI(api_key=GROQ_API_KEY, base_url="https://api.groq.com/openai/v1")


def _format_chunks(chunks: list[Chunk]) -> str:
    parts = []
    for i, c in enumerate(chunks):
        parts.append(
            f"[Chunk {i+1}] {c.file_path} lines {c.line_start}-{c.line_end} ({c.symbol_name})\n"
            f"{c.text[:600]}"
        )
    return "\n\n".join(parts)


def _parse_response(text: str, chunks: list[Chunk]) -> Answer:
    """Parse the plain-text response into an Answer object, with fallbacks."""
    def _get(pattern: str, default: str = "") -> str:
        m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        return m.group(1).strip() if m else default

    claim = _get(r"CLAIM:\s*(.+?)(?:\n[A-Z]+:|$)", text[:200])
    confidence_raw = _get(r"CONFIDENCE:\s*(\w+)").lower()
    confidence = confidence_raw if confidence_raw in ("high", "medium", "low") else "low"
    reasoning = _get(r"REASONING:\s*(.+?)(?:\nFILE:|$)", "No reasoning provided.")
    file_path = _get(r"FILE:\s*(.+?)(?:\n|$)")
    lines_raw = _get(r"LINES:\s*(\d+)-(\d+)", "")
    snippet = _get(r"SNIPPET:\s*(.+?)(?:\n[A-Z]+:|$)", "")[:500]

    # Parse line numbers
    line_m = re.search(r"LINES:\s*(\d+)-(\d+)", text)
    line_start = int(line_m.group(1)) if line_m else (chunks[0].line_start if chunks else 1)
    line_end = int(line_m.group(2)) if line_m else (chunks[0].line_end if chunks else 1)

    # Validate file_path against actual chunks; fall back to top chunk
    valid_paths = {c.file_path for c in chunks}
    if file_path not in valid_paths and chunks:
        file_path = chunks[0].file_path
        line_start = chunks[0].line_start
        line_end = chunks[0].line_end
        snippet = chunks[0].text[:300]

    if not claim:
        claim = f"See {file_path} lines {line_start}-{line_end} for relevant code."

    citations = [Citation(
        file_path=file_path,
        line_start=line_start,
        line_end=line_end,
        snippet=snippet[:500] if snippet else chunks[0].text[:300] if chunks else "",
    )]

    return Answer(claim=claim, confidence=confidence, reasoning=reasoning, code_citations=citations)


def _call_with_backoff(client: OpenAI, model: str, messages: list) -> tuple[str, int]:
    delay = 65 if LLM_PROVIDER == "gemini" else 10
    max_wait = 300
    while True:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=0,
                max_tokens=512,
            )
            text = resp.choices[0].message.content or ""
            tokens = resp.usage.total_tokens if resp.usage else 0
            return text, tokens
        except Exception as e:
            msg = str(e)
            if not any(k in msg for k in ("429", "rate_limit", "Rate limit", "quota")):
                raise
            m = re.search(r"try again in (\d+)m(\d+)", msg)
            wait = int(m.group(1)) * 60 + int(m.group(2)) + 5 if m else delay
            if not m:
                delay = min(delay * 2, max_wait)
            print(f"[rate limit] waiting {wait}s before retry...")
            time.sleep(wait)


def ask(question: str, chunks: list[Chunk], model: str = LLM_MODEL) -> tuple[Answer, int]:
    client = _make_raw_client()
    context = _format_chunks(chunks)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Code chunks:\n\n{context}\n\nQuestion: {question}"},
    ]
    text, token_count = _call_with_backoff(client, model, messages)
    answer = _parse_response(text, chunks)
    return answer, token_count
