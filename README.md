<h1 align="center">🔮 codeoracle</h1>

<p align="center">
  <em>Ask any GitHub repository questions in plain English.</em><br/>
  Hybrid RAG · Local LLM · Agentic Eval Harness · Zero API calls during inference.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-blue?style=flat-square&logo=python" />
  <img src="https://img.shields.io/badge/FastAPI-0.111-009688?style=flat-square&logo=fastapi" />
  <img src="https://img.shields.io/badge/Qdrant-vector%20DB-red?style=flat-square" />
  <img src="https://img.shields.io/badge/Ollama-llama3.2%3A3b-black?style=flat-square" />
  <img src="https://img.shields.io/badge/license-MIT-green?style=flat-square" />
</p>

---

## 🧠 What is codeoracle?

**codeoracle** is an end-to-end agentic code intelligence system. Paste any public GitHub repository URL, ask a question in plain English, and get a grounded answer — complete with **source citations**, **confidence scores**, and **per-answer quality metrics** computed entirely locally.

No vendor LLM API required. No cloud graders. No black boxes.

Built to demonstrate the full lifecycle of a production RAG system: ingestion → retrieval → generation → evaluation → regression testing.

---

## ✨ Key Features

- 🔍 **Hybrid retrieval** — BM25 keyword search fused with semantic dense embeddings via Reciprocal Rank Fusion (RRF), then reranked with a cross-encoder
- 🌳 **AST-aware chunking** — tree-sitter splits code at function/class boundaries, not arbitrary token windows — preserving semantic meaning
- 🤖 **Fully local inference** — Ollama `llama3.2:3b` answers questions; no Groq, OpenAI, or cloud LLM keys needed
- 📊 **Agentic eval harness** — three independent graders run after every answer: faithfulness, context precision, and keep-rate reward model
- 🗂️ **Auto-indexing** — paste any GitHub repo URL and it clones, chunks, and indexes automatically on first use
- 🕓 **Answer history** — sidebar stores all previous Q&A sessions with full answer recall; no re-querying needed
- 🧪 **Regression diffing** — compare two eval snapshots to detect metric regressions across retrieval mode changes
- 🌐 **Multi-language** — supports Python, JavaScript, TypeScript, Java, Go, Rust, Ruby, C, C++, C#

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                      INGEST PIPELINE                    │
│  GitHub URL → git clone (depth=1) → tree-sitter AST    │
│  → Chunk(file, lines, symbol, text)                     │
│  → BM25 index (rank-bm25)                               │
│  → Dense embeddings (BGE-small) → Qdrant                │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                    HYBRID RETRIEVAL                     │
│  BM25 top-20  ──┐                                       │
│                 ├──► RRF fusion (k=60) ──► top-20       │
│  Dense top-20 ──┘         ↓                             │
│               cross-encoder rerank (ms-marco-MiniLM)    │
│                         → top-10 chunks                 │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                     QA AGENT                            │
│  chunks → prompt → Ollama llama3.2:3b                   │
│  → Answer { claim, confidence, reasoning, citations }   │
└─────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────┐
│                   AGENTIC GRADERS                       │
│  Faithfulness     → cross-encoder similarity score      │
│  Context Prec.    → cross-encoder similarity score      │
│  Keep Rate        → reward-model-deberta-v3-large-v2    │
│  (all local — zero API calls during eval)               │
└─────────────────────────────────────────────────────────┘
```

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| 🧩 **Chunking** | `tree-sitter` — AST-based, language-aware splitting |
| 🔤 **BM25** | `rank-bm25` — sparse keyword retrieval |
| 🧬 **Embeddings** | `BAAI/bge-small-en-v1.5` — CPU-friendly dense vectors |
| 🗄️ **Vector DB** | Qdrant (Docker) |
| 🔀 **Fusion** | Reciprocal Rank Fusion (k=60) |
| 📐 **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| 🤖 **LLM** | Ollama `llama3.2:3b` via OpenAI-compatible API |
| 📏 **Faithfulness grader** | Cross-encoder similarity |
| 🏆 **Keep-rate grader** | `OpenAssistant/reward-model-deberta-v3-large-v2` |
| ⚡ **Backend** | FastAPI |
| 🎨 **Frontend** | Vanilla JS/CSS — no build step, embedded in server |
| 📦 **Package manager** | `uv` |

---

## 📊 Benchmark Results

Evaluated on **50 hand-curated questions** across `fastapi/fastapi`, `psf/requests`, and `pydantic/pydantic`.

| Mode | Faithfulness | Context Precision | Keep Rate | File Overlap |
|------|:-----------:|:-----------------:|:---------:|:------------:|
| 🥇 Hybrid + Rerank | **0.521** | **0.52** | **48%** | 0.200 |
| 🥈 Hybrid (no rerank) | 0.454 | 0.45 | 40% | 0.300 |
| 🥉 BM25 only | 0.380 | 0.342 | 34% | 0.180 |

> Cross-encoder reranking adds **+0.067 faithfulness** and **+8% keep rate** over plain hybrid. All graders run locally — zero LLM API calls during eval. Full eval completes in ~11 minutes on CPU.

---

## 🖥️ Screenshots

<p align="center">
  <img src="screenshots/demo-1.png" width="48%" />
  &nbsp;&nbsp;
  <img src="screenshots/demo-2.png" width="48%" />
</p>

<p align="center"><em>Left: Querying abdullahahsen05/genAI-rag &nbsp;|&nbsp; Right: Answer with citations + eval metrics panel</em></p>

---

## 🚀 Quick Start

### Prerequisites

- Python 3.12+, [uv](https://docs.astral.sh/uv/)
- [Docker](https://www.docker.com/) (for Qdrant)
- [Ollama](https://ollama.com/) with `llama3.2:3b`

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

### Run

```bash
docker compose up -d            # start Qdrant
ollama serve                    # start Ollama (or use tray app)
python -m code_eval_harness serve
# → open http://127.0.0.1:8000
```

Paste any GitHub repo (e.g. `tiangolo/sqlmodel`), ask a question — it indexes automatically on first use.

---

## 🧪 Eval Harness CLI

```bash
# Run full eval against the golden dataset
python -m code_eval_harness eval run \
  --dataset src/code_eval_harness/eval/golden_dataset.jsonl \
  --mode hybrid

# Diff two snapshots to catch regressions
python -m code_eval_harness eval diff snapshots/snap_A.json snapshots/snap_B.json

# Manual search and ask
python -m code_eval_harness search "dependency injection" --repo fastapi/fastapi --mode hybrid
python -m code_eval_harness ask "how does Depends work" --repo fastapi/fastapi
```

---

## 📁 Project Structure

```
src/code_eval_harness/
├── ingest/          # clone, AST chunk, BM25 + Qdrant index
├── retrieve/        # bm25, dense, hybrid (RRF + rerank)
├── agents/          # QA agent, Pydantic response schemas
├── eval/
│   ├── graders/     # deterministic, model_graded, keep_rate
│   ├── runner.py    # orchestrates eval loop
│   ├── snapshot.py  # JSON snapshots + regression diff
│   ├── report.py    # metric tables
│   └── golden_dataset.jsonl   # 50 Q&A pairs
├── api/             # FastAPI server + embedded frontend
├── cli.py           # click CLI (ingest / search / ask / eval / serve)
└── config.py        # paths, model names, env
```

---

## 🔒 Privacy

Everything runs on your machine. The only network calls are:
- `git clone` to fetch the repository you specify
- Ollama model inference (local process)

No code, no questions, and no answers ever leave your machine.

---

## 📄 License

MIT
