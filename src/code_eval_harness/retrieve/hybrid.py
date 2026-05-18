from __future__ import annotations
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.retrieve import bm25 as bm25_mod
from code_eval_harness.retrieve import dense as dense_mod

RRF_K = 60


def _rrf_score(rank: int) -> float:
    return 1.0 / (RRF_K + rank + 1)


def search(query: str, repo: str, top_k: int = 10) -> list[Chunk]:
    bm25_results = bm25_mod.search(query, repo, top_k=20)
    dense_results = dense_mod.search(query, repo, top_k=20)

    scores: dict[str, float] = {}
    chunk_map: dict[str, Chunk] = {}

    for rank, chunk in enumerate(bm25_results):
        key = f"{chunk.file_path}:{chunk.line_start}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
        chunk_map[key] = chunk

    for rank, chunk in enumerate(dense_results):
        key = f"{chunk.file_path}:{chunk.line_start}"
        scores[key] = scores.get(key, 0.0) + _rrf_score(rank)
        chunk_map[key] = chunk

    ranked_keys = sorted(scores, key=lambda k: scores[k], reverse=True)
    return [chunk_map[k] for k in ranked_keys[:top_k]]


def search_with_graph(query: str, repo: str, top_k: int = 10) -> list[Chunk]:
    from code_eval_harness.retrieve.symbol_graph import rerank_with_graph
    candidates = search(query, repo, top_k=20)
    return rerank_with_graph(candidates, query, repo, top_k=top_k)
