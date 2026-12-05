"""Hybrid retrieval: dense (Chroma) + BM25, fused with RRF, then a cross-encoder rerank.

Work is split into stages so that only one model is in memory at a time:
  1. candidates(): the embedding model (in Ollama) embeds the queries;
  2. rerank():     Ollama is emptied, the cross-encoder loads, scores, and is freed.
A batch of queries (the evaluation) goes through each stage once, so every model is
loaded once per batch instead of once per question.

Only chunks of effective documents are searchable. Superseded versions stay in the
index for traceability but are never returned.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field

from rank_bm25 import BM25Okapi

from app import config, index, model_manager
from app.chunking import Chunk

TOKEN = re.compile(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*")
STOPWORDS = set(
    "a an and are as at be by can do does for from how in is it its of on or the this to "
    "what when where which who whom why will with within must shall should after before".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


@dataclass
class Hit:
    chunk: Chunk
    rrf: float = 0.0
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rerank: float | None = None
    extra: dict = field(default_factory=dict)

    def brief(self) -> dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "chunk_sha256": hashlib.sha256(self.chunk.text.encode("utf-8")).hexdigest()[:16],
            "rrf": round(self.rrf, 5),
            "dense_rank": self.dense_rank,
            "bm25_rank": self.bm25_rank,
            "rerank": None if self.rerank is None else round(self.rerank, 4),
        }


def rrf_fuse(rankings: list[list[str]], k: int = config.RRF_K) -> list[tuple[str, float]]:
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, cid in enumerate(ranking):
            scores[cid] += 1.0 / (k + rank + 1)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class Retriever:
    def __init__(self, *, use_bm25: bool = True, use_reranker: bool = True,
                 collection: str = index.COLLECTION, chunks: list[Chunk] | None = None,
                 where: dict | None = None, effective_only: bool = True,
                 query_instruction: str = config.QUERY_INSTRUCTION, top_k: int = config.TOP_K):
        """Defaults search the controlled documents (effective versions only).

        The same class searches the deviation history by passing its collection and chunks.
        """
        self.use_bm25 = use_bm25
        self.use_reranker = use_reranker
        self.query_instruction = query_instruction
        self.top_k = top_k
        pool = chunks if chunks is not None else index.load_chunks()
        self.pool = [c for c in pool if c.is_effective] if effective_only else list(pool)
        self.where = where if where is not None else ({"status": "Effective"} if effective_only else None)
        self.by_id = {c.chunk_id: c for c in self.pool}
        self.bm25 = BM25Okapi([tokenize(c.embed_text()) for c in self.pool])
        self.col = index.collection(collection)
        self.index_version = index.manifest()["index_version"]

    # Stage 1 - embedding model only
    def candidates(self, queries: list[str]) -> list[list[Hit]]:
        prompts = [f"Instruct: {self.query_instruction}\nQuery: {q}" for q in queries]
        vectors = model_manager.embed(prompts)
        n = config.CANDIDATES_PER_RETRIEVER
        out = []
        for query, vec in zip(queries, vectors):
            kwargs = {"where": self.where} if self.where else {}
            res = self.col.query(query_embeddings=[vec], n_results=min(n, len(self.pool)), **kwargs)
            dense = [cid for cid in res["ids"][0] if cid in self.by_id]
            rankings = [dense]
            bm25: list[str] = []
            if self.use_bm25:
                scores = self.bm25.get_scores(tokenize(query))
                order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
                bm25 = [self.pool[i].chunk_id for i in order[:n] if scores[i] > 0]
                rankings.append(bm25)
            keep = config.RERANK_POOL if self.use_reranker else self.top_k
            hits = []
            for cid, score in rrf_fuse(rankings)[:keep]:
                hits.append(
                    Hit(
                        chunk=self.by_id[cid],
                        rrf=score,
                        dense_rank=dense.index(cid) + 1 if cid in dense else None,
                        bm25_rank=bm25.index(cid) + 1 if cid in bm25 else None,
                    )
                )
            out.append(hits)
        return out

    # Stage 2 - cross-encoder only (Ollama emptied first by model_manager.reranker)
    def rerank(self, queries: list[str], candidate_lists: list[list[Hit]]) -> list[list[Hit]]:
        if not self.use_reranker:
            return [hits[: self.top_k] for hits in candidate_lists]
        pairs = [(q, h.chunk.text) for q, hits in zip(queries, candidate_lists) for h in hits]
        with model_manager.reranker() as ce:
            scores = ce.predict(pairs, batch_size=16, show_progress_bar=False) if pairs else []
        i = 0
        out = []
        for hits in candidate_lists:
            for h in hits:
                h.rerank = float(scores[i])
                i += 1
            out.append(sorted(hits, key=lambda h: h.rerank, reverse=True)[: self.top_k])
        return out

    def search(self, query: str) -> list[Hit]:
        return self.rerank([query], self.candidates([query]))[0]
