from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import tree_sitter_python as tspython
from tree_sitter import Language, Parser

PY_LANGUAGE = Language(tspython.language())
_parser = Parser(PY_LANGUAGE)

MAX_TOKENS = 2000
AVG_CHARS_PER_TOKEN = 4


@dataclass
class Chunk:
    file_path: str
    line_start: int
    line_end: int
    symbol_name: str
    chunk_type: str  # function | class | method | module
    text: str


def _approx_tokens(text: str) -> int:
    return len(text) // AVG_CHARS_PER_TOKEN


def _node_text(source: bytes, node) -> str:
    return source[node.start_byte:node.end_byte].decode("utf-8", errors="replace")


def _chunk_class_body(source: bytes, class_node, file_path: str, class_name: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    header_end = class_node.start_point[0]
    methods = []
    for child in class_node.children:
        if child.type == "block":
            for item in child.children:
                if item.type == "function_definition":
                    methods.append(item)
    if not methods:
        text = _node_text(source, class_node)
        chunks.append(Chunk(
            file_path=file_path,
            line_start=class_node.start_point[0] + 1,
            line_end=class_node.end_point[0] + 1,
            symbol_name=class_name,
            chunk_type="class",
            text=text,
        ))
        return chunks
    for method in methods:
        name_node = method.child_by_field_name("name")
        method_name = name_node.text.decode() if name_node else "unknown"
        text = _node_text(source, method)
        chunks.append(Chunk(
            file_path=file_path,
            line_start=method.start_point[0] + 1,
            line_end=method.end_point[0] + 1,
            symbol_name=f"{class_name}.{method_name}",
            chunk_type="method",
            text=text,
        ))
    return chunks


def chunk_file(file_path: Path, repo_root: Path) -> list[Chunk]:
    try:
        source = file_path.read_bytes()
    except (OSError, PermissionError):
        return []
    rel_path = str(file_path.relative_to(repo_root)).replace("\\", "/")
    tree = _parser.parse(source)
    root = tree.root_node
    chunks: list[Chunk] = []

    module_lines: list[str] = []
    for child in root.children:
        if child.type in ("import_statement", "import_from_statement", "expression_statement"):
            if child.type == "expression_statement":
                first = child.children[0] if child.children else None
                if first and first.type == "string":
                    module_lines.append(_node_text(source, child))
            else:
                module_lines.append(_node_text(source, child))
        elif child.type == "function_definition":
            name_node = child.child_by_field_name("name")
            fn_name = name_node.text.decode() if name_node else "unknown"
            text = _node_text(source, child)
            chunks.append(Chunk(
                file_path=rel_path,
                line_start=child.start_point[0] + 1,
                line_end=child.end_point[0] + 1,
                symbol_name=fn_name,
                chunk_type="function",
                text=text,
            ))
        elif child.type == "class_definition":
            name_node = child.child_by_field_name("name")
            class_name = name_node.text.decode() if name_node else "unknown"
            text = _node_text(source, child)
            if _approx_tokens(text) > MAX_TOKENS:
                chunks.extend(_chunk_class_body(source, child, rel_path, class_name))
            else:
                chunks.append(Chunk(
                    file_path=rel_path,
                    line_start=child.start_point[0] + 1,
                    line_end=child.end_point[0] + 1,
                    symbol_name=class_name,
                    chunk_type="class",
                    text=text,
                ))

    if module_lines:
        text = "\n".join(module_lines)
        chunks.insert(0, Chunk(
            file_path=rel_path,
            line_start=1,
            line_end=len(module_lines),
            symbol_name="<module>",
            chunk_type="module",
            text=text,
        ))
    return chunks
