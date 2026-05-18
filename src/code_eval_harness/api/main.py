from __future__ import annotations
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
import json
from code_eval_harness.retrieve import hybrid as hybrid_mod
from code_eval_harness.retrieve import bm25 as bm25_mod
from code_eval_harness.agents import qa
from code_eval_harness.api.sse import answer_to_sse_stream

app = FastAPI(title="code-eval-harness")


class AskRequest(BaseModel):
    question: str
    repo: str
    mode: str = "hybrid"
    model: str | None = None


@app.post("/ask")
async def ask_endpoint(req: AskRequest):
    if req.mode == "hybrid":
        chunks = hybrid_mod.search(req.question, req.repo, top_k=10)
    else:
        chunks = bm25_mod.search(req.question, req.repo, top_k=10)

    from code_eval_harness.config import LLM_MODEL
    model = req.model or LLM_MODEL
    answer, _ = qa.ask(req.question, chunks, model=model)
    answer_dict = answer.model_dump()

    return EventSourceResponse(answer_to_sse_stream(answer_dict))


@app.get("/health")
async def health():
    return {"status": "ok"}
