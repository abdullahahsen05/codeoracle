from __future__ import annotations
import json
import pickle
from pathlib import Path
from rank_bm25 import BM25Okapi
from rich.progress import track
from code_eval_harness.ingest.chunker import chunk_file, Chunk
from code_eval_harness.config import DATA_DIR


def _repo_data_dir(repo: str) -> Path:
    d = DATA_DIR / repo.replace("/", "__") / "_index"
    d.mkdir(parents=True, exist_ok=True)
    return d


def chunks_path(repo: str) -> Path:
    return _repo_data_dir(repo) / "chunks.jsonl"


def bm25_path(repo: str) -> Path:
    return _repo_data_dir(repo) / "bm25.pkl"


def _tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"[a-z0-9_]+", text.lower())


_CODE_GLOBS = ["*.py", "*.js", "*.ts", "*.jsx", "*.tsx", "*.java", "*.go", "*.rs", "*.rb", "*.cpp", "*.c", "*.cs"]


def _find_source_files(repo_root: Path) -> list[Path]:
    files = []
    for pattern in _CODE_GLOBS:
        files.extend(repo_root.rglob(pattern))
    # Deduplicate and exclude node_modules / .git / __pycache__
    seen = set()
    result = []
    for f in files:
        parts = set(f.parts)
        if parts & {"node_modules", ".git", "__pycache__", ".venv", "venv"}:
            continue
        if f not in seen:
            seen.add(f)
            result.append(f)
    return result


def build_index(repo: str, repo_root: Path) -> list[Chunk]:
    source_files = _find_source_files(repo_root)
    if not source_files:
        raise ValueError(f"No supported source files found in {repo_root}. Supported: {', '.join(_CODE_GLOBS)}")
    all_chunks: list[Chunk] = []
    for f in track(source_files, description="Chunking files"):
        all_chunks.extend(chunk_file(f, repo_root))

    cp = chunks_path(repo)
    with cp.open("w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c.__dict__) + "\n")

    if not all_chunks:
        raise ValueError(f"No code chunks produced for {repo}. The files may be empty or unsupported.")
    corpus = [_tokenize(c.text) for c in all_chunks]
    bm25 = BM25Okapi(corpus)
    with bm25_path(repo).open("wb") as fh:
        pickle.dump(bm25, fh)

    return all_chunks


def load_chunks(repo: str) -> list[Chunk]:
    cp = chunks_path(repo)
    if not cp.exists():
        raise FileNotFoundError(f"No chunks index for {repo}. Run ingest first.")
    chunks = []
    with cp.open(encoding="utf-8") as fh:
        for line in fh:
            data = json.loads(line)
            chunks.append(Chunk(**data))
    return chunks


def load_bm25(repo: str) -> BM25Okapi:
    bp = bm25_path(repo)
    if not bp.exists():
        raise FileNotFoundError(f"No BM25 index for {repo}. Run ingest first.")
    with bp.open("rb") as fh:
        return pickle.load(fh)
