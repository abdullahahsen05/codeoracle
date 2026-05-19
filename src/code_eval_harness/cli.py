from __future__ import annotations
import json
import click
from rich.console import Console
from rich.table import Table
from rich import print as rprint

console = Console()


@click.group()
def main():
    """code-eval-harness: Code Q&A + eval framework."""


@main.command()
@click.option("--repo", required=True, help="GitHub repo in owner/repo format")
@click.option("--skip-dense", is_flag=True, default=False, help="Skip dense (Qdrant) indexing")
@click.option("--build-graph", is_flag=True, default=False, help="Build symbol call graph for hybrid_graph mode")
def ingest(repo: str, skip_dense: bool, build_graph: bool):
    """Clone and index a GitHub repository."""
    from code_eval_harness.ingest.cloner import clone_repo
    from code_eval_harness.ingest.indexer import build_index
    from code_eval_harness.retrieve.dense import index_chunks

    console.print(f"[bold]Cloning[/bold] {repo}...")
    repo_root = clone_repo(repo)
    console.print(f"[green]Cloned to {repo_root}[/green]")

    console.print("[bold]Building BM25 index...[/bold]")
    chunks = build_index(repo, repo_root)
    console.print(f"[green]{len(chunks)} chunks indexed (BM25)[/green]")

    if not skip_dense:
        console.print("[bold]Embedding chunks into Qdrant...[/bold]")
        index_chunks(repo, chunks)
        console.print(f"[green]{len(chunks)} chunks embedded (dense)[/green]")

    if build_graph:
        console.print("[bold]Building symbol call graph...[/bold]")
        from code_eval_harness.retrieve.symbol_graph import build_graph as _build_graph
        g = _build_graph(repo, repo_root)
        console.print(f"[green]{g.number_of_nodes()} symbols, {g.number_of_edges()} edges[/green]")

    console.print(f"[bold green]Ingest complete for {repo}[/bold green]")


@main.command()
@click.argument("query")
@click.option("--repo", required=True, help="GitHub repo in owner/repo format")
@click.option("--mode", default="hybrid", type=click.Choice(["bm25", "dense", "hybrid", "hybrid_graph"]), show_default=True)
@click.option("--top-k", default=5, show_default=True)
def search(query: str, repo: str, mode: str, top_k: int):
    """Search chunks in an indexed repository."""
    if mode == "bm25":
        from code_eval_harness.retrieve.bm25 import search as bm25_search
        results = bm25_search(query, repo, top_k=top_k)
    elif mode == "dense":
        from code_eval_harness.retrieve.dense import search as dense_search
        results = dense_search(query, repo, top_k=top_k)
    elif mode == "hybrid_graph":
        from code_eval_harness.retrieve.hybrid import search_with_graph
        results = search_with_graph(query, repo, top_k=top_k)
    else:
        from code_eval_harness.retrieve.hybrid import search as hybrid_search
        results = hybrid_search(query, repo, top_k=top_k)

    table = Table(title=f"Top {top_k} results [{mode}] for: {query[:60]}")
    table.add_column("#", width=3)
    table.add_column("File", style="cyan")
    table.add_column("Lines", width=10)
    table.add_column("Symbol", style="green")
    table.add_column("Snippet", max_width=60)

    for i, chunk in enumerate(results, 1):
        snippet = chunk.text[:120].replace("\n", " ")
        table.add_row(str(i), chunk.file_path, f"{chunk.line_start}-{chunk.line_end}", chunk.symbol_name, snippet)

    console.print(table)


@main.command()
@click.argument("question")
@click.option("--repo", required=True, help="GitHub repo in owner/repo format")
@click.option("--mode", default="hybrid", type=click.Choice(["bm25", "dense", "hybrid"]), show_default=True)
@click.option("--model", default=None, help="Override LLM model")
def ask(question: str, repo: str, mode: str, model: str | None):
    """Ask a question about a repository."""
    from code_eval_harness.config import LLM_MODEL
    if mode == "bm25":
        from code_eval_harness.retrieve.bm25 import search as search_fn
        chunks = search_fn(question, repo, top_k=10)
    elif mode == "dense":
        from code_eval_harness.retrieve.dense import search as search_fn
        chunks = search_fn(question, repo, top_k=10)
    else:
        from code_eval_harness.retrieve.hybrid import search as search_fn
        chunks = search_fn(question, repo, top_k=10)

    from code_eval_harness.agents.qa import ask as qa_ask
    console.print(f"[bold]Asking:[/bold] {question}")
    console.print(f"[dim]Retrieved {len(chunks)} chunks...[/dim]")
    answer, tokens = qa_ask(question, chunks, model=model or LLM_MODEL)

    console.print(f"\n[bold cyan]Answer:[/bold cyan] {answer.claim}")
    console.print(f"[dim]Confidence: {answer.confidence} | Tokens: {tokens}[/dim]")
    console.print(f"\n[bold]Reasoning:[/bold] {answer.reasoning}")
    console.print("\n[bold]Citations:[/bold]")
    for c in answer.code_citations:
        console.print(f"  [green]{c.file_path}[/green] lines {c.line_start}-{c.line_end}")
        console.print(f"  [dim]{c.snippet[:200]}[/dim]")


@main.group()
def eval():
    """Evaluation commands."""


@eval.command("run")
@click.option("--dataset", required=True, help="Path to golden_dataset.jsonl")
@click.option("--mode", default="hybrid", type=click.Choice(["bm25", "dense", "hybrid", "hybrid_graph"]), show_default=True)
@click.option("--model", default=None, help="Override LLM model (e.g. llama-3.1-8b-instant)")
@click.option("--output", default=None, help="Output snapshot path (auto-generated if not set)")
def eval_run(dataset: str, mode: str, model: str | None, output: str | None):
    """Run full eval against the golden dataset."""
    from code_eval_harness.eval.dataset import load_dataset
    from code_eval_harness.eval.runner import run_eval
    from code_eval_harness.eval.snapshot import save_snapshot
    from code_eval_harness.eval.report import render_results_table

    entries = load_dataset(dataset)
    console.print(f"[bold]Running eval on {len(entries)} entries (mode={mode})...[/bold]")
    results = run_eval(entries, mode=mode, model=model)

    snap_path = save_snapshot(results)
    console.print(f"[green]Snapshot saved to {snap_path}[/green]")

    report = render_results_table(results)
    console.print(report)


@eval.command("diff")
@click.argument("snap_a")
@click.argument("snap_b")
@click.option("--threshold", default=0.1, show_default=True)
def eval_diff(snap_a: str, snap_b: str, threshold: float):
    """Show regression diff between two eval snapshots."""
    from code_eval_harness.eval.snapshot import compare
    from code_eval_harness.eval.report import render_regression_report

    diffs = compare(snap_a, snap_b, threshold=threshold)
    report = render_regression_report(diffs, snap_a, snap_b)
    console.print(report)


@main.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True)
def serve(host: str, port: int):
    """Start the Q&A web server."""
    import uvicorn
    console.print(f"[bold green]Starting server at http://{host}:{port}[/bold green]")
    uvicorn.run("code_eval_harness.api.main:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
