from __future__ import annotations
import re
import pickle
from pathlib import Path
import networkx as nx
import tree_sitter_python as tspython
from tree_sitter import Language, Parser
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.config import DATA_DIR

PY_LANGUAGE = Language(tspython.language())
_parser = Parser(PY_LANGUAGE)


def _graph_path(repo: str) -> Path:
    return DATA_DIR / repo.replace("/", "__") / "_index" / "symbol_graph.pkl"


def build_graph(repo: str, repo_root: Path) -> nx.DiGraph:
    g = nx.DiGraph()
    py_files = list(repo_root.rglob("*.py"))

    for fpath in py_files:
        try:
            source = fpath.read_bytes()
        except OSError:
            continue
        rel = str(fpath.relative_to(repo_root)).replace("\\", "/")
        tree = _parser.parse(source)
        root = tree.root_node

        for node in root.children:
            if node.type == "function_definition":
                name_node = node.child_by_field_name("name")
                if name_node:
                    sym = name_node.text.decode()
                    g.add_node(sym, file=rel, line=node.start_point[0] + 1)
            elif node.type == "class_definition":
                cls_name_node = node.child_by_field_name("name")
                cls_name = cls_name_node.text.decode() if cls_name_node else None
                if cls_name:
                    g.add_node(cls_name, file=rel, line=node.start_point[0] + 1)
                for child in node.children:
                    if child.type == "block":
                        for item in child.children:
                            if item.type == "function_definition":
                                m_node = item.child_by_field_name("name")
                                if m_node and cls_name:
                                    sym = f"{cls_name}.{m_node.text.decode()}"
                                    g.add_node(sym, file=rel, line=item.start_point[0] + 1)

        # Extract call references
        calls = _find_calls(source, root)
        for caller, callee in calls:
            if caller and callee:
                g.add_edge(caller, callee)

    path = _graph_path(repo)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(g, f)
    return g


def _find_calls(source: bytes, root) -> list[tuple[str, str]]:
    edges = []
    current_fn: str | None = None

    def walk(node):
        nonlocal current_fn
        if node.type == "function_definition":
            name_node = node.child_by_field_name("name")
            prev = current_fn
            current_fn = name_node.text.decode() if name_node else None
            for child in node.children:
                walk(child)
            current_fn = prev
        elif node.type == "call":
            fn_node = node.child_by_field_name("function")
            if fn_node and current_fn:
                callee = source[fn_node.start_byte:fn_node.end_byte].decode("utf-8", errors="replace")
                callee = callee.split(".")[-1]  # strip obj prefix
                edges.append((current_fn, callee))
            for child in node.children:
                walk(child)
        else:
            for child in node.children:
                walk(child)

    walk(root)
    return edges


def load_graph(repo: str) -> nx.DiGraph | None:
    path = _graph_path(repo)
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def rerank_with_graph(chunks: list[Chunk], query: str, repo: str, top_k: int = 10) -> list[Chunk]:
    g = load_graph(repo)
    if g is None:
        return chunks[:top_k]

    query_tokens = set(re.findall(r"[a-z_][a-z0-9_]*", query.lower()))
    graph_nodes = {n.lower(): n for n in g.nodes}

    query_symbols = {graph_nodes[t] for t in query_tokens if t in graph_nodes}

    def graph_bonus(chunk: Chunk) -> float:
        if not query_symbols:
            return 0.0
        chunk_tokens = set(re.findall(r"[a-z_][a-z0-9_]*", chunk.text.lower()))
        chunk_syms = {graph_nodes[t] for t in chunk_tokens if t in graph_nodes}
        neighbors: set[str] = set()
        for sym in chunk_syms:
            neighbors.update(g.successors(sym))
            neighbors.update(g.predecessors(sym))
        shared = len(query_symbols & (chunk_syms | neighbors))
        return shared / (len(query_symbols) + 1)

    scored = [(c, graph_bonus(c)) for c in chunks]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [c for c, _ in scored[:top_k]]
