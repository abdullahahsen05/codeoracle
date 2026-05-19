# codeoracle

> Ask any GitHub repository questions in plain English. Paste a repo URL, ask a question, get a grounded answer with source citations — and an eval score telling you how trustworthy the answer is.

![codeoracle demo](screenshots/demo-2.png)

---

## What it does

codeoracle is a local code Q&A system with a built-in eval harness. Point it at any GitHub repo, ask a question, and it:

1. **Auto-indexes** the repo (clones it, chunks by AST boundaries, builds BM25 + dense embeddings)
2. **Retrieves** relevant code chunks via hybrid search (BM25 + BGE-small + RRF fusion + cross-encoder rerank)
3. **Answers** using a local LLM (Ollama llama3.2:3b) with source citations
4. **Grades** every answer with three local graders (faithfulness, context precision, keep rate) — no API calls

Everything runs locally. No data leaves your machine.

---

## Screenshots

| Ask a question | Answer with citations and eval metrics |
|---|---|
| ![demo 1](screenshots/demo-1.png) | ![demo 2](screenshots/demo-2.png) |

---

## Quick Start

### Prerequisites

- Python 3.12+, [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (for Qdrant)
- [Ollama](https://ollama.com/) with `llama3.2:3b` pulled

```bash
ollama pull llama3.2:3b
```

### Install

```bash
git clone https://github.com/abdullahahsen05/codeoracle.git
cd codeoracle
uv sync
cp .env.example .env
```

### Start services

```bash
docker compose up -d   # Qdrant on port 6333
ollama serve           # or use the Ollama tray app
```

### Launch the web UI

```bash
python -m code_eval_harness serve
# open http://127.0.0.1:8000
```

Paste any GitHub repo (e.g. `fastapi/fastapi`), type a question, hit **Ask**. The repo is indexed automatically on first use.

---

## CLI Usage

```bash
# Ingest a repo manually
python -m code_eval_harness ingest --repo fastapi/fastapi

# Search chunks
python -m code_eval_harness search "dependency injection" --repo fastapi/fastapi --mode hybrid

# Ask a question
python -m code_eval_harness ask "how does dependency injection work" --repo fastapi/fastapi

# Run the eval harness (50-question golden dataset)
python -m code_eval_harness eval run --dataset src/code_eval_harness/eval/golden_dataset.jsonl

# Diff two eval snapshots
python -m code_eval_harness eval diff snapshots/snap_A.json snapshots/snap_B.json
```

---

## Architecture

```
Question
  → auto-index repo (clone → AST chunk → BM25 + Qdrant)
  → hybrid retrieve   (BM25 top-20 + dense top-20 → RRF → cross-encoder rerank → top-10)
  → LLM answer        (Ollama llama3.2:3b, citations required)
  → grade answer      (faithfulness · context precision · keep rate — all local)
  → return to UI
```

### Stack

| Concern | Choice |
|---|---|
| LLM | Ollama `llama3.2:3b` (fully local) |
| Embeddings | `BAAI/bge-small-en-v1.5` (CPU) |
| Vector DB | Qdrant (Docker) |
| Chunking | tree-sitter AST (function/class boundaries) |
| BM25 | rank-bm25 |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Keep-rate grader | `OpenAssistant/reward-model-deberta-v3-large-v2` |
| Backend | FastAPI |
| Frontend | Vanilla JS + CSS (embedded, no build step) |

Supports: `.py`, `.js`, `.ts`, `.jsx`, `.tsx`, `.java`, `.go`, `.rs`, `.rb`, `.cpp`, `.c`, `.cs`

---

## Eval Results

Benchmarked on 50 hand-curated questions across `fastapi/fastapi`, `psf/requests`, and `pydantic/pydantic`.

| Mode | Faithfulness | Context Precision | Keep Rate | File Overlap |
|------|-------------|-------------------|-----------|--------------|
| Hybrid + Rerank | **0.521** | **0.52** | **48%** | 0.200 |
| Hybrid (no rerank) | 0.454 | 0.45 | 40% | 0.300 |
| BM25 only | 0.380 | 0.342 | 34% | 0.180 |

Cross-encoder reranking adds **+0.067 faithfulness** vs plain hybrid. All graders run locally — no LLM API calls during eval.

---

## Retrieval Modes

| Mode | Description |
|---|---|
| `bm25` | Keyword search only — fast, no GPU needed |
| `dense` | Semantic search via BGE-small embeddings + Qdrant |
| `hybrid` | RRF fusion of BM25 + dense, then cross-encoder rerank (default) |

---

## Project Structure

```
src/code_eval_harness/
  ingest/        # clone, AST chunk, BM25 + Qdrant index
  retrieve/      # bm25, dense, hybrid (RRF + rerank)
  agents/        # QA agent, Pydantic schemas
  eval/          # dataset, runner, graders, snapshots, reports
  api/           # FastAPI server + embedded frontend
  cli.py         # click CLI
  config.py      # paths, model names, env vars
```

---

## Environment Variables

Copy `.env.example` to `.env`. No API keys are required for core functionality (everything runs locally). Optional keys enable observability.

```
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
```
