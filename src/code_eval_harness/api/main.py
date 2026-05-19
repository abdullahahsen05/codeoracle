from __future__ import annotations
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from code_eval_harness.retrieve import hybrid as hybrid_mod
from code_eval_harness.agents import qa
from code_eval_harness.agents.schemas import Answer
from code_eval_harness.config import LLM_MODEL, DATA_DIR

app = FastAPI(title="Code Q&A")


def _indexed_repos() -> list[str]:
    base = Path(DATA_DIR)
    if not base.exists():
        return []
    return sorted(
        d.name.replace("__", "/", 1)
        for d in base.iterdir()
        if d.is_dir() and (d / "_index" / "chunks.jsonl").exists()
    )


def _ensure_indexed(repo: str) -> None:
    """Clone and index a repo if it hasn't been indexed yet."""
    from code_eval_harness.ingest.indexer import chunks_path
    if chunks_path(repo).exists():
        return
    if not repo or "/" not in repo or len(repo.split("/")) != 2:
        raise HTTPException(400, f"Invalid repo format. Use owner/repo (e.g. django/django)")
    try:
        from code_eval_harness.ingest.cloner import clone_repo
        from code_eval_harness.ingest.indexer import build_index
        from code_eval_harness.retrieve.dense import index_chunks
        print(f"[ingest] Cloning {repo}...")
        repo_root = clone_repo(repo)
        print(f"[ingest] Building BM25 index for {repo}...")
        chunks = build_index(repo, repo_root)
        print(f"[ingest] Embedding {len(chunks)} chunks into Qdrant...")
        index_chunks(repo, chunks)
        print(f"[ingest] Done — {len(chunks)} chunks indexed for {repo}")
    except Exception as e:
        raise HTTPException(500, f"Failed to index {repo}: {e}")


class AskRequest(BaseModel):
    question: str
    repo: str
    mode: str = "hybrid"


class EvalMetrics(BaseModel):
    faithfulness: float
    context_precision: float
    answer_relevance: float
    keep_rate_score: float
    keep_rate_accept: bool


class AskResponse(BaseModel):
    claim: str
    confidence: str
    reasoning: str
    citations: list[dict]
    auto_indexed: bool = False
    metrics: EvalMetrics | None = None
    low_confidence_tip: str | None = None


@app.get("/repos")
def list_repos():
    return {"repos": _indexed_repos()}


@app.get("/indexed/{owner}/{name}")
def check_indexed(owner: str, name: str):
    repo = f"{owner}/{name}"
    from code_eval_harness.ingest.indexer import chunks_path
    return {"indexed": chunks_path(repo).exists()}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    if not req.question.strip():
        raise HTTPException(400, "question is empty")
    repo_slash = req.repo.strip().strip("/")
    repo = repo_slash.replace("/", "__")

    was_indexed = Path(DATA_DIR / repo / "_index" / "chunks.jsonl").exists()
    _ensure_indexed(repo_slash)

    if req.mode == "hybrid":
        chunks = hybrid_mod.search(req.question, repo, top_k=10)
    elif req.mode == "bm25":
        from code_eval_harness.retrieve import bm25 as bm25_mod
        chunks = bm25_mod.search(req.question, repo, top_k=10)
    elif req.mode == "dense":
        from code_eval_harness.retrieve import dense as dense_mod
        chunks = dense_mod.search(req.question, repo, top_k=10)
    else:
        raise HTTPException(400, f"unknown mode: {req.mode}")

    chunks = chunks[:6]
    answer: Answer
    answer, _ = qa.ask(req.question, chunks, model=LLM_MODEL)

    # Run local graders — same models used in eval harness, no API calls
    metrics = None
    try:
        from code_eval_harness.eval.graders import model_graded, keep_rate as kr_mod
        mg = model_graded.grade(answer, chunks, req.question, "")
        kr = kr_mod.grade(answer, req.question)
        metrics = EvalMetrics(
            faithfulness=round(mg.faithfulness, 3),
            context_precision=round(mg.context_precision, 3),
            answer_relevance=round(mg.answer_relevance, 3),
            keep_rate_score=round(float(kr.rationale.split("score=")[1].split(" ")[0]), 3) if "score=" in kr.rationale else 0.0,
            keep_rate_accept=kr.would_accept,
        )
    except Exception as e:
        print(f"[metrics] grader error: {e}")

    tip = None
    if answer.confidence == "low" or (metrics and not metrics.keep_rate_accept and metrics.faithfulness < 0.4):
        words = req.question.lower().split()
        if not any(w in req.question for w in ["(", "def ", "class ", "."]):
            tip = "Try naming a specific function, class, or file — e.g. 'How does `authenticate()` work?' instead of a broad concept."
        else:
            tip = "The retrieved chunks may not contain a direct answer. Try rephrasing with different keywords or a more specific scope."

    return AskResponse(
        claim=answer.claim,
        confidence=answer.confidence,
        reasoning=answer.reasoning,
        auto_indexed=not was_indexed,
        metrics=metrics,
        low_confidence_tip=tip,
        citations=[
            {
                "file_path": c.file_path,
                "line_start": c.line_start,
                "line_end": c.line_end,
                "snippet": c.snippet,
            }
            for c in answer.code_citations
        ],
    )


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(content=_HTML)


_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Codebase · Q&A</title>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500&family=Share+Tech+Mono&display=swap" rel="stylesheet">
<style>
:root {
  --bg: #f5f7f5;
  --bg2: #eef2ee;
  --surface: #ffffff;
  --surface-2: #f0f4f0;
  --surface-3: #e8ede8;
  --border: #d4ddd4;
  --border-hi: #b8ccb8;
  --accent: #0d6e3f;
  --accent-mid: #1a8f52;
  --accent-light: #e6f4ec;
  --accent-faint: #f0faf4;
  --text: #111a13;
  --text-muted: #3d5c44;
  --text-dim: #7a9980;
  --red: #c0392b;
  --red-bg: #fdf2f2;
  --yellow: #5a7a0a;
  --yellow-bg: #f8fce8;
  --sb: 290px;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body {
  height: 100%; overflow: hidden;
  background: #e8f5ee;
  background-image:
    radial-gradient(ellipse at 0% 0%, #c8ecd8 0%, transparent 55%),
    radial-gradient(ellipse at 100% 100%, #d4ecdf 0%, transparent 50%),
    radial-gradient(ellipse at 60% 30%, #edf8f2 0%, transparent 60%),
    linear-gradient(160deg, #dff2e8 0%, #f0f8f3 50%, #e4f4ec 100%);
  color: var(--text);
  font-family: 'IBM Plex Mono', monospace;
  font-size: 14px;
  line-height: 1.6;
}
::-webkit-scrollbar { width: 4px; height: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border-hi); border-radius: 2px; }

.shell { display: flex; height: 100vh; }

/* sidebar */
.sb { width: var(--sb); min-width: var(--sb); background: rgba(255,255,255,0.82); backdrop-filter: blur(12px); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
.sb-top { padding: 24px 22px 20px; border-bottom: 1px solid var(--border); background: rgba(255,255,255,0.6); }
.sb-logo { font-size: 15px; letter-spacing: 0.04em; color: var(--accent); font-weight: 500; }
.sb-logo span { color: var(--border-hi); }
.sb-tagline { font-size: 11px; color: var(--text-dim); margin-top: 4px; }
.sb-label { padding: 18px 22px 8px; font-size: 10px; letter-spacing: 0.14em; text-transform: uppercase; color: var(--text-dim); font-weight: 500; }
.sb-list { flex: 1; overflow-y: auto; scrollbar-width: thin; scrollbar-color: var(--border) transparent; }
.sb-empty { padding: 20px 22px; font-size: 13px; color: var(--text-dim); line-height: 1.9; }
.sb-item { padding: 13px 16px 13px 18px; border-bottom: 1px solid var(--border); cursor: pointer; border-left: 3px solid transparent; transition: background 0.12s, border-color 0.12s; }
.sb-item:hover { background: var(--accent-faint); border-left-color: var(--accent-mid); }
.sb-item-repo { font-size: 10px; letter-spacing: 0.06em; color: var(--accent); margin-bottom: 4px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.sb-item-q { font-size: 12px; color: var(--text-muted); line-height: 1.5; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }
.sb-item-time { font-size: 10px; color: var(--text-dim); margin-top: 5px; }
.sb-item-ans { font-size: 11px; color: var(--text-dim); line-height: 1.5; margin-top: 6px; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; font-style: italic; border-left: 2px solid var(--border); padding-left: 8px; }

/* main */
.main { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
.main-scroll { flex: 1; overflow-y: auto; scrollbar-width: thin; scrollbar-color: var(--border) transparent; }
.main-inner { max-width: 820px; margin: 0 auto; padding: 48px 44px 80px; }

/* section header */
.section-header { display: flex; align-items: center; gap: 12px; margin-bottom: 26px; }
.section-header-line { flex: 1; height: 1px; background: var(--border); }
.section-title { font-size: 10px; letter-spacing: 0.18em; text-transform: uppercase; color: var(--text-dim); white-space: nowrap; font-weight: 500; }

/* form */
.form-row { display: flex; gap: 12px; margin-bottom: 12px; }
.fg { display: flex; flex-direction: column; gap: 6px; }
.fg.repo { flex: 1; }
.fg.mode { min-width: 140px; }
.fl { font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; color: var(--text-dim); font-weight: 500; }
input[list], select {
  background: rgba(255,255,255,0.9);
  border: 1px solid var(--border);
  color: var(--text);
  padding: 11px 14px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 14px;
  outline: none;
  width: 100%;
  -webkit-appearance: none;
  transition: border-color 0.15s, box-shadow 0.15s;
  border-radius: 4px;
}
input[list]:focus, select:focus {
  border-color: var(--accent-mid);
  box-shadow: 0 0 0 3px var(--accent-light);
}
input[list]::placeholder { color: var(--text-dim); }
textarea {
  width: 100%;
  background: rgba(255,255,255,0.9);
  border: 1px solid var(--border);
  color: var(--text);
  padding: 14px 16px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 14px;
  line-height: 1.7;
  resize: none;
  outline: none;
  min-height: 100px;
  transition: border-color 0.15s, box-shadow 0.15s;
  margin-bottom: 12px;
  border-radius: 4px;
}
textarea:focus {
  border-color: var(--accent-mid);
  box-shadow: 0 0 0 3px var(--accent-light);
}
textarea::placeholder { color: var(--text-dim); font-size: 14px; }
.ask-row { display: flex; align-items: center; justify-content: space-between; }
.hint { font-size: 11px; color: var(--text-dim); }
.hint kbd { background: var(--surface-2); border: 1px solid var(--border); padding: 2px 6px; font-family: 'IBM Plex Mono', monospace; font-size: 10px; color: var(--text-muted); border-radius: 3px; }
.ask-btn {
  background: var(--accent);
  border: none;
  color: #fff;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 11px;
  letter-spacing: 0.14em;
  text-transform: uppercase;
  padding: 11px 26px;
  cursor: pointer;
  transition: background 0.15s, box-shadow 0.15s;
  border-radius: 4px;
  font-weight: 500;
}
.ask-btn:hover:not(:disabled) { background: var(--accent-mid); box-shadow: 0 2px 8px rgba(13,110,63,0.25); }
.ask-btn:disabled { opacity: 0.35; cursor: not-allowed; }

/* divider */
.divider { height: 1px; background: var(--border); margin: 36px 0; }

/* status */
.status { display: none; align-items: center; gap: 14px; padding: 4px 0 24px; }
.status.active { display: flex; }
.dot-wrap { display: flex; gap: 5px; align-items: center; }
.dot { width: 7px; height: 7px; border-radius: 50%; background: var(--accent); animation: blink 0.9s ease-in-out infinite; }
.dot:nth-child(2) { animation-delay: 0.2s; }
.dot:nth-child(3) { animation-delay: 0.4s; }
@keyframes blink { 0%,100% { opacity:1; } 50% { opacity:0.15; } }
.status-txt { font-size: 13px; color: var(--text-muted); }
.status-sub { font-size: 11px; color: var(--text-dim); margin-top: 3px; }

/* answer */
.answer { display: none; animation: rise 0.3s ease; }
.answer.active { display: block; }
@keyframes rise { from { opacity:0; transform:translateY(8px); } to { opacity:1; transform:translateY(0); } }
.ans-meta { display: flex; align-items: center; gap: 10px; margin-bottom: 20px; font-size: 11px; }
.ans-repo { color: var(--accent); letter-spacing: 0.04em; font-weight: 500; }
.ans-pipe { color: var(--border-hi); }
.ans-mode { color: var(--text-dim); }
.claim { font-family: 'IBM Plex Mono', monospace; font-size: 19px; font-weight: 400; line-height: 1.55; color: var(--text); margin-bottom: 16px; }
.conf-row { margin-bottom: 28px; }
.conf-chip { font-size: 10px; letter-spacing: 0.1em; text-transform: uppercase; font-weight: 500; padding: 4px 10px; display: inline-block; border-radius: 3px; }
.ch-high { color: var(--accent); background: var(--accent-light); border: 1px solid var(--border-hi); }
.ch-medium { color: #7a5a0a; background: #fdf8e8; border: 1px solid #ddd0a0; }
.ch-low { color: var(--red); background: var(--red-bg); border: 1px solid #f0c0b8; }
.sec-label { font-size: 10px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--text-dim); font-weight: 500; margin-bottom: 12px; }
.reasoning { font-size: 15px; line-height: 1.85; color: var(--text-muted); margin-bottom: 32px; }
.cit { border: 1px solid var(--border); border-left: 3px solid var(--accent-mid); margin-bottom: 10px; overflow: hidden; border-radius: 4px; background: rgba(255,255,255,0.85); }
.cit:hover { border-left-color: var(--accent); box-shadow: 0 1px 6px rgba(13,110,63,0.08); }
.cit-head { display: flex; align-items: center; gap: 10px; padding: 8px 14px; background: var(--surface-2); border-bottom: 1px solid var(--border); }
.cit-file { font-size: 12px; color: var(--accent); flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 500; }
.cit-lines { font-size: 10px; color: var(--text-dim); white-space: nowrap; background: var(--surface-3); padding: 2px 7px; border-radius: 10px; }
.cit-code { padding: 14px 16px; background: var(--bg2); font-size: 12px; line-height: 1.8; color: var(--text-muted); overflow-x: auto; white-space: pre; }
.err { margin-top: 10px; padding: 13px 16px; border: 1px solid #f0c0b8; border-left: 3px solid var(--red); background: var(--red-bg); font-size: 13px; color: var(--red); border-radius: 4px; }

/* metrics panel */
.metrics-toggle { display: flex; align-items: center; gap: 10px; margin-top: 32px; cursor: pointer; user-select: none; }
.metrics-toggle-label { font-size: 10px; letter-spacing: 0.16em; text-transform: uppercase; color: var(--text-dim); font-weight: 500; transition: color 0.15s; }
.metrics-toggle:hover .metrics-toggle-label { color: var(--accent); }
.metrics-toggle-line { flex: 1; height: 1px; background: var(--border); }
.metrics-toggle-icon { font-size: 10px; color: var(--text-dim); transition: transform 0.2s, color 0.15s; }
.metrics-toggle:hover .metrics-toggle-icon { color: var(--accent); }
.metrics-toggle.open .metrics-toggle-icon { transform: rotate(180deg); }
.metrics-panel { display: none; margin-top: 14px; border: 1px solid var(--border); background: rgba(255,255,255,0.85); padding: 20px 22px; border-radius: 4px; animation: rise 0.2s ease; }
.metrics-panel.open { display: block; }
.metrics-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 18px 36px; }
.metric-name { font-size: 10px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--text-dim); margin-bottom: 7px; display: flex; justify-content: space-between; }
.metric-val { color: var(--text-muted); font-weight: 500; }
.metric-bar-bg { height: 4px; background: var(--bg2); border-radius: 2px; overflow: hidden; }
.metric-bar-fill { height: 100%; border-radius: 2px; transition: width 0.6s ease; }
.bar-high { background: var(--accent); }
.bar-mid { background: #8aaa20; }
.bar-low { background: var(--red); }
.kr-row { margin-top: 16px; padding-top: 14px; border-top: 1px solid var(--border); display: flex; align-items: center; gap: 12px; font-size: 11px; }
.kr-label { color: var(--text-dim); letter-spacing: 0.08em; text-transform: uppercase; font-size: 10px; }
.kr-accept { color: var(--accent); font-weight: 500; }
.kr-reject { color: var(--red); font-weight: 500; }

/* tip */
.tip-box { margin-top: 16px; padding: 14px 16px; border: 1px solid #d4e8a0; border-left: 3px solid var(--yellow); background: var(--yellow-bg); font-size: 13px; color: var(--text-muted); line-height: 1.7; border-radius: 4px; }
.tip-box strong { color: var(--yellow); display: block; font-size: 10px; letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 5px; }
</style>
</head>
<body>
<div class="shell">
  <aside class="sb">
    <div class="sb-top">
      <div class="sb-logo">CODE<span>/</span>QA</div>
      <div class="sb-tagline">Ask anything about any GitHub repo</div>
    </div>
    <div class="sb-label">History</div>
    <div class="sb-list" id="sbList">
      <div class="sb-empty" id="sbEmpty">No questions yet.<br>Paste a repo URL<br>and start asking.</div>
    </div>
  </aside>

  <main class="main">
    <div class="main-scroll">
      <div class="main-inner">

        <div class="section-header">
          <span class="section-title">Query</span>
          <div class="section-header-line"></div>
        </div>

        <div class="form-row">
          <div class="fg repo">
            <span class="fl">Repository</span>
            <input id="repo" list="repo-list" placeholder="github.com/owner/repo" autocomplete="off">
            <datalist id="repo-list"></datalist>
          </div>
          <div class="fg mode">
            <span class="fl">Mode</span>
            <select id="mode">
              <option value="hybrid">hybrid</option>
              <option value="bm25">bm25</option>
              <option value="dense">dense</option>
            </select>
          </div>
        </div>

        <textarea id="question" rows="3" placeholder="What would you like to know about this codebase?"></textarea>

        <div class="ask-row">
          <span class="hint"><kbd>Ctrl</kbd> <kbd>Enter</kbd></span>
          <button class="ask-btn" id="askBtn" onclick="askQuestion()">Ask &rarr;</button>
        </div>

        <div class="divider"></div>

        <div class="status" id="status">
          <div class="dot-wrap"><div class="dot"></div><div class="dot"></div><div class="dot"></div></div>
          <div>
            <div class="status-txt" id="statusTxt">Thinking...</div>
            <div class="status-sub" id="statusSub"></div>
          </div>
        </div>

        <div class="answer" id="answer">
          <div class="section-header">
            <span class="section-title">Result</span>
            <div class="section-header-line"></div>
          </div>
          <div class="ans-meta">
            <span class="ans-repo" id="ansRepo"></span>
            <span class="ans-pipe">//</span>
            <span class="ans-mode" id="ansMode"></span>
          </div>
          <div class="claim" id="claim"></div>
          <div class="conf-row"><span class="conf-chip" id="confChip"></span></div>
          <div class="sec-label">Reasoning</div>
          <div class="reasoning" id="reasoning"></div>
          <div class="sec-label">Sources</div>
          <div id="citations"></div>

          <div id="tipBox"></div>

          <div class="metrics-toggle" id="metricsToggle" onclick="toggleMetrics()" style="display:none">
            <span class="metrics-toggle-label">Eval Metrics</span>
            <div class="metrics-toggle-line"></div>
            <span class="metrics-toggle-icon">&#9660;</span>
          </div>
          <div class="metrics-panel" id="metricsPanel">
            <div class="metrics-grid" id="metricsGrid"></div>
            <div class="kr-row" id="krRow"></div>
          </div>
        </div>

        <div id="errBox"></div>

      </div>
    </div>
  </main>
</div>

<script>
const HK = 'codeqa_h';
function hLoad() { try { return JSON.parse(localStorage.getItem(HK) || '[]'); } catch { return []; } }
function hSave(a) { localStorage.setItem(HK, JSON.stringify(a.slice(0, 60))); }
function ago(ts) {
  const d = (Date.now() - ts) / 1000;
  if (d < 60) return 'just now';
  if (d < 3600) return Math.floor(d/60) + 'm ago';
  if (d < 86400) return Math.floor(d/3600) + 'h ago';
  return Math.floor(d/86400) + 'd ago';
}
function hRender() {
  const list = document.getElementById('sbList');
  const empty = document.getElementById('sbEmpty');
  const items = hLoad();
  list.querySelectorAll('.sb-item').forEach(e => e.remove());
  empty.style.display = items.length ? 'none' : '';
  items.forEach(item => {
    const el = document.createElement('div');
    el.className = 'sb-item';
    el.innerHTML = '<div class="sb-item-repo">' + esc(item.repo) + '</div>'
      + '<div class="sb-item-q">' + esc(item.q) + '</div>'
      + (item.ans ? '<div class="sb-item-ans">' + esc(item.ans) + '</div>' : '')
      + '<div class="sb-item-time">' + ago(item.ts) + '</div>';
    el.onclick = () => {
      document.getElementById('repo').value = item.repo;
      document.getElementById('question').value = item.q;
      if (item.mode) document.getElementById('mode').value = item.mode;
      if (item.data) renderAnswer(item.data, item.repo, item.mode || 'hybrid');
      else document.getElementById('question').focus();
    };
    list.appendChild(el);
  });
}
function hAdd(repo, q, data, mode) {
  const items = hLoad().filter(i => !(i.repo === repo && i.q === q));
  items.unshift({ repo, q, ans: data.claim, mode, data, ts: Date.now() });
  hSave(items);
  hRender();
}
function norm(raw) {
  let s = raw.trim().replace(/[.]git$/, '');
  const m = s.match(/github[.]com[/]([^/]+[/][^/]+)/);
  if (m) return m[1];
  if (/^[^/]+[/][^/]+$/.test(s)) return s;
  return s;
}
async function loadRepos() {
  try {
    const { repos } = await (await fetch('/repos')).json();
    const dl = document.getElementById('repo-list');
    const inp = document.getElementById('repo');
    repos.forEach(r => { const o = document.createElement('option'); o.value = r; dl.appendChild(o); });
    if (repos.length && !inp.value) inp.value = repos[0];
  } catch(_) {}
}
async function askQuestion() {
  const rawRepo = document.getElementById('repo').value;
  const q = document.getElementById('question').value.trim();
  const mode = document.getElementById('mode').value;
  if (!q || !rawRepo) return;
  const repo = norm(rawRepo);
  document.getElementById('repo').value = repo;
  document.getElementById('askBtn').disabled = true;
  document.getElementById('answer').classList.remove('active');
  document.getElementById('errBox').innerHTML = '';

  const parts = repo.split('/');
  let indexed = false;
  try { indexed = (await (await fetch('/indexed/' + parts[0] + '/' + parts[1])).json()).indexed; } catch(_) {}

  document.getElementById('statusTxt').textContent = indexed ? 'Retrieving and reasoning...' : 'Indexing ' + repo + '...';
  document.getElementById('statusSub').textContent = indexed ? '' : 'First time — cloning and building index. Takes 1-3 minutes.';
  document.getElementById('status').classList.add('active');

  try {
    const res = await fetch('/ask', { method:'POST', headers:{'Content-Type':'application/json'}, body: JSON.stringify({question:q, repo, mode}), signal: AbortSignal.timeout(600000) });
    if (!res.ok) { const e = await res.json(); throw new Error(e.detail || res.statusText); }
    const d = await res.json();
    if (d.auto_indexed) loadRepos();
    hAdd(repo, q, d, mode);
    renderAnswer(d, repo, mode);
  } catch(e) {
    document.getElementById('errBox').innerHTML = '<div class="err">' + esc(e.message) + '</div>';
  } finally {
    document.getElementById('status').classList.remove('active');
    document.getElementById('askBtn').disabled = false;
  }
}
function renderAnswer(d, repo, mode) {
  document.getElementById('ansRepo').textContent = repo;
  document.getElementById('ansMode').textContent = mode;
  document.getElementById('claim').textContent = d.claim;

  const cc = document.getElementById('confChip');
  cc.textContent = d.confidence + ' confidence';
  cc.className = 'conf-chip ch-' + d.confidence;

  document.getElementById('reasoning').textContent = d.reasoning;

  const cits = document.getElementById('citations');
  cits.innerHTML = '';
  (d.citations || []).forEach(c => {
    const el = document.createElement('div');
    el.className = 'cit';
    el.innerHTML = '<div class="cit-head"><span class="cit-file">' + esc(c.file_path) + '</span><span class="cit-lines">L' + c.line_start + ' &ndash; ' + c.line_end + '</span></div><div class="cit-code">' + esc(c.snippet) + '</div>';
    cits.appendChild(el);
  });

  document.getElementById('tipBox').innerHTML = d.low_confidence_tip
    ? '<div class="tip-box"><strong>&#9651; Suggestion</strong>' + esc(d.low_confidence_tip) + '</div>'
    : '';

  const toggle = document.getElementById('metricsToggle');
  const grid = document.getElementById('metricsGrid');
  const krRow = document.getElementById('krRow');
  if (d.metrics) {
    const m = d.metrics;
    grid.innerHTML = [['Faithfulness', m.faithfulness], ['Context Precision', m.context_precision], ['Answer Relevance', m.answer_relevance]].map(([name, val]) => {
      const pct = Math.round(val * 100);
      const cls = val >= 0.6 ? 'bar-high' : val >= 0.35 ? 'bar-mid' : 'bar-low';
      return '<div class="metric-row"><div class="metric-name"><span>' + name + '</span><span class="metric-val">' + val.toFixed(3) + '</span></div><div class="metric-bar-bg"><div class="metric-bar-fill ' + cls + '" style="width:' + pct + '%"></div></div></div>';
    }).join('');
    const accept = m.keep_rate_accept;
    krRow.innerHTML = '<span class="kr-label">Reward Model</span><span class="' + (accept ? 'kr-accept' : 'kr-reject') + '">' + (accept ? '&#10003; would accept' : '&#10007; would reject') + '</span><span style="font-size:10px;color:var(--text-dim)">score ' + m.keep_rate_score.toFixed(3) + '</span>';
    toggle.style.display = 'flex';
    document.getElementById('metricsPanel').classList.remove('open');
    toggle.classList.remove('open');
  } else {
    toggle.style.display = 'none';
  }

  document.getElementById('answer').classList.add('active');
  document.getElementById('main-scroll') && document.getElementById('main-scroll').scrollTo(0, 0);
}

function toggleMetrics() {
  const panel = document.getElementById('metricsPanel');
  const toggle = document.getElementById('metricsToggle');
  panel.classList.toggle('open');
  toggle.classList.toggle('open');
}
function esc(s) { return String(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
document.getElementById('question').addEventListener('keydown', e => { if (e.key==='Enter' && (e.ctrlKey||e.metaKey)) askQuestion(); });
loadRepos();
hRender();
</script>
</body>
</html>"""
