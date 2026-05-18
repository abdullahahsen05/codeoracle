from __future__ import annotations
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct, Query
from code_eval_harness.ingest.chunker import Chunk
from code_eval_harness.config import QDRANT_URL, EMBEDDING_MODEL

VECTOR_SIZE = 384
BATCH_SIZE = 32
UPSERT_BATCH = 256  # upsert in smaller batches to avoid timeout


@lru_cache(maxsize=1)
def _model() -> SentenceTransformer:
    return SentenceTransformer(EMBEDDING_MODEL)


@lru_cache(maxsize=1)
def _client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=120)


def _collection_name(repo: str) -> str:
    return "chunks_" + repo.replace("/", "__")


def index_chunks(repo: str, chunks: list[Chunk]) -> None:
    client = _client()
    model = _model()
    col = _collection_name(repo)
    existing = [c.name for c in client.get_collections().collections]
    if col not in existing:
        client.create_collection(col, vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE))

    texts = [c.text for c in chunks]
    all_points = []
    for i in range(0, len(texts), BATCH_SIZE):
        batch_texts = texts[i:i + BATCH_SIZE]
        batch_chunks = chunks[i:i + BATCH_SIZE]
        embeddings = model.encode(batch_texts, normalize_embeddings=True)
        for j, (emb, chunk) in enumerate(zip(embeddings, batch_chunks)):
            all_points.append(PointStruct(
                id=i + j,
                vector=emb.tolist(),
                payload={
                    "file_path": chunk.file_path,
                    "line_start": chunk.line_start,
                    "line_end": chunk.line_end,
                    "symbol_name": chunk.symbol_name,
                    "chunk_type": chunk.chunk_type,
                    "text": chunk.text,
                }
            ))

    for i in range(0, len(all_points), UPSERT_BATCH):
        client.upsert(collection_name=col, points=all_points[i:i + UPSERT_BATCH], wait=True)


def search(query: str, repo: str, top_k: int = 20) -> list[Chunk]:
    client = _client()
    model = _model()
    col = _collection_name(repo)
    qvec = model.encode([query], normalize_embeddings=True)[0].tolist()
    results = client.query_points(collection_name=col, query=qvec, limit=top_k).points
    chunks = []
    for r in results:
        p = r.payload
        chunks.append(Chunk(
            file_path=p["file_path"],
            line_start=p["line_start"],
            line_end=p["line_end"],
            symbol_name=p["symbol_name"],
            chunk_type=p["chunk_type"],
            text=p["text"],
        ))
    return chunks
