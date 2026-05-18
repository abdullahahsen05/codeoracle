from __future__ import annotations
import re
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.ingest.indexer import load_chunks, load_bm25


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9_]+", text.lower())


def search(query: str, repo: str, top_k: int = 20) -> list[Chunk]:
    chunks = load_chunks(repo)
    bm25 = load_bm25(repo)
    tokens = _tokenize(query)
    scores = bm25.get_scores(tokens)
    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [chunks[i] for i in ranked[:top_k]]
