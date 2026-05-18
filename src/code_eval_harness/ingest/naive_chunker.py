"""Fixed-window chunker for Benchmark 1 side A (naive vs hybrid)."""
from __future__ import annotations
from pathlib import Path
from code_eval_harness.ingest.chunker import Chunk

WINDOW_TOKENS = 1024
OVERLAP_TOKENS = 100
AVG_CHARS = 4


def chunk_file_naive(file_path: Path, repo_root: Path) -> list[Chunk]:
    try:
        text = file_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    rel = str(file_path.relative_to(repo_root)).replace("\\", "/")
    lines = text.splitlines()
    chunks: list[Chunk] = []
    window_chars = WINDOW_TOKENS * AVG_CHARS
    overlap_chars = OVERLAP_TOKENS * AVG_CHARS

    pos = 0
    while pos < len(text):
        chunk_text = text[pos:pos + window_chars]
        # Find line start/end
        prefix = text[:pos]
        line_start = prefix.count("\n") + 1
        line_end = line_start + chunk_text.count("\n")
        chunks.append(Chunk(
            file_path=rel,
            line_start=line_start,
            line_end=line_end,
            symbol_name="<window>",
            chunk_type="module",
            text=chunk_text,
        ))
        pos += window_chars - overlap_chars
        if pos >= len(text):
            break
    return chunks
