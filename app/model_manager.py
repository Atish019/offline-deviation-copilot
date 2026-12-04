"""Sequential model loading: at most one model in memory at any moment.

Ollama is started with OLLAMA_MAX_LOADED_MODELS=1, so it already swaps its own
models (embedder <-> LLM). The reranker runs in this Python process via
sentence-transformers, outside Ollama's control, so before loading it we
explicitly evict every Ollama model, and we free the reranker right after use.
"""

from __future__ import annotations

import gc
from contextlib import contextmanager
from typing import Iterator

import ollama

from app import config

_client = ollama.Client(host=config.OLLAMA_HOST)


def loaded_ollama_models() -> list[str]:
    return [m.model for m in _client.ps().models]


def unload_ollama_models() -> None:
    """Ask Ollama to drop every model it currently holds in RAM."""
    for name in loaded_ollama_models():
        _client.generate(model=name, prompt="", keep_alive=0)


def embed(texts: list[str]) -> list[list[float]]:
    resp = _client.embed(model=config.EMBED_MODEL, input=texts, keep_alive=config.KEEP_ALIVE)
    return [list(v) for v in resp.embeddings]


def chat(messages: list[dict], *, model: str | None = None, schema: dict | None = None) -> str:
    resp = _client.chat(
        model=model or config.LLM_MODEL,
        messages=messages,
        format=schema,
        options=config.LLM_OPTIONS,
        keep_alive=config.KEEP_ALIVE,
        think=False,
    )
    return resp.message.content


@contextmanager
def reranker() -> Iterator["CrossEncoder"]:  # noqa: F821
    """Load the cross-encoder only for the duration of the `with` block."""
    unload_ollama_models()
    import torch
    from sentence_transformers import CrossEncoder

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = CrossEncoder(config.RERANK_MODEL, device=device)
    try:
        yield model
    finally:
        del model
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
