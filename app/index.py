"""Build and open the local search index (Chroma for vectors, chunks.jsonl for BM25).

The index version is a hash of the chunk texts plus the embedding model name. It goes
into every audit entry, so an answer can always be traced to the exact index it used
(SOP-QA-003 section 6.5: a change to the index is a controlled change).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from datetime import datetime, timezone

from app import config
from app.chunking import Chunk, load_corpus

CHUNKS_PATH = config.INDEX_DIR / "chunks.jsonl"
CHROMA_DIR = config.INDEX_DIR / "chroma"
MANIFEST_PATH = config.INDEX_DIR / "manifest.json"
COLLECTION = "controlled_documents"
EMBED_BATCH = 16


def _chroma_client():
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=str(CHROMA_DIR), settings=Settings(anonymized_telemetry=False)
    )


def _version_of(chunks: list[Chunk]) -> str:
    h = hashlib.sha256(config.EMBED_MODEL.encode())
    for c in chunks:
        h.update(json.dumps(c.to_dict(), sort_keys=True).encode())
    return h.hexdigest()[:12]


def _embed_all(chunks: list[Chunk]) -> list[list[float]]:
    from app import model_manager

    vectors: list[list[float]] = []
    for i in range(0, len(chunks), EMBED_BATCH):
        vectors.extend(model_manager.embed([c.embed_text() for c in chunks[i : i + EMBED_BATCH]]))
    return vectors


def _add(client, name: str, chunks: list[Chunk], vectors: list[list[float]]) -> None:
    col = client.create_collection(name, metadata={"hnsw:space": "cosine"})
    col.add(
        ids=[c.chunk_id for c in chunks],
        embeddings=vectors,
        documents=[c.text for c in chunks],
        metadatas=[{"doc_id": c.doc_id, "version": c.version, "status": c.status, "section": c.section,
                    "date": c.effective_date} for c in chunks],
    )


def build() -> dict:
    """Two collections: controlled documents (for answers) and closed deviations (for similar cases)."""
    from app.deviations import HISTORY_COLLECTION, as_chunk, load_history

    chunks = load_corpus()
    history = [as_chunk(r) for r in load_history()]
    for group in (chunks, history):
        ids = [c.chunk_id for c in group]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate chunk ids")

    t0 = time.perf_counter()
    doc_vectors = _embed_all(chunks)
    history_vectors = _embed_all(history)
    embed_seconds = time.perf_counter() - t0

    if CHROMA_DIR.exists():
        shutil.rmtree(CHROMA_DIR)
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    client = _chroma_client()
    _add(client, COLLECTION, chunks, doc_vectors)
    _add(client, HISTORY_COLLECTION, history, history_vectors)
    with CHUNKS_PATH.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")

    manifest = {
        "index_version": _version_of(chunks + history),
        "embed_model": config.EMBED_MODEL,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "chunks": len(chunks),
        "effective_chunks": sum(c.is_effective for c in chunks),
        "history_records": len(history),
        "documents": sorted({c.source_file for c in chunks}) + sorted({c.source_file for c in history}),
        "embed_seconds": round(embed_seconds, 1),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_chunks() -> list[Chunk]:
    if not CHUNKS_PATH.exists():
        raise FileNotFoundError("No index yet. Run:  python -m scripts.build_index")
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f]


def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def collection(name: str = COLLECTION):
    return _chroma_client().get_collection(name)
