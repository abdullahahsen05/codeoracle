from __future__ import annotations
from functools import lru_cache
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.retrieve import bm25 as bm25_mod
from code_eval_harness.retrieve import dense as dense_mod

RRF_K = 60


def _rrf_score(rank: int) -> float:
    return 1.0 / (RRF_K + rank + 1)


@lru_cache(maxsize=1)
def _cross_encoder():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", max_length=512)


def _expand_query(query: str) -> list[str]:
    """Use local Ollama to generate code-focused search terms."""
    try:
        from openai import OpenAI
        from code_eval_harness.config import OLLAMA_BASE_URL, OLLAMA_MODEL, LLM_PROVIDER
        if LLM_PROVIDER != "ollama":
            return [query]
        client = OpenAI(api_key="ollama", base_url=OLLAMA_BASE_URL)
        prompt = (
            "Given this question about a Python codebase, write 2 short search queries "
            "using code terms (function names, parameter names, decorators, class names) "
            "that would find the relevant source code. Output only 2 queries, one per line.\n\n"
            f"Question: {query}"
        )
        resp = client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=60,
        )
        lines = [l.strip() for l in resp.choices[0].message.content.strip().split("\n") if l.strip()]
        return [query] + lines[:2]
    except Exception:
        return [query]


def _rrf_merge(results_list: list[list[Chunk]]) -> dict:
    scores: dict[tuple, float] = {}
    chunk_map: dict[tuple, Chunk] = {}
    for results in results_list:
        for rank, chunk in enumerate(results):
            key = (chunk.file_path, chunk.line_start)
            scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
            chunk_map[key] = chunk
    return scores, chunk_map


def search(query: str, repo: str, top_k: int = 10, expand: bool = False) -> list[Chunk]:
    queries = _expand_query(query) if expand else [query]

    all_results = []
    for q in queries:
        bm25_results = bm25_mod.search(q, repo, top_k=20)
        dense_results = dense_mod.search(q, repo, top_k=20)
        all_results.extend([bm25_results, dense_results])

    scores: dict[tuple, float] = {}
    chunk_map: dict[tuple, Chunk] = {}
    for results in all_results:
        for rank, chunk in enumerate(results):
            key = (chunk.file_path, chunk.line_start)
            scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
            chunk_map[key] = chunk

    # Get top-20 candidates then rerank with cross-encoder
    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    candidates = [chunk_map[k] for k in ranked_keys[:20]]

    if len(candidates) <= top_k:
        return candidates

    ce = _cross_encoder()
    ce_scores = ce.predict([(query, c.text[:400]) for c in candidates])
    reranked = sorted(zip(ce_scores, candidates), key=lambda x: x[0], reverse=True)
    return [c for _, c in reranked[:top_k]]


def search_with_graph(query: str, repo: str, top_k: int = 10) -> list[Chunk]:
    from code_eval_harness.retrieve.symbol_graph import rerank_with_graph
    candidates = search(query, repo, top_k=20, expand=True)
    return rerank_with_graph(candidates, query, repo, top_k=top_k)
