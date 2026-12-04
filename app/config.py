"""Central settings. Everything model-related is pinned here so the audit log can record it."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Offline + no telemetry even if scripts/env.sh was not sourced.
for _k, _v in {
    "HF_HOME": str(PROJECT_ROOT / "models" / "hf"),
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "ANONYMIZED_TELEMETRY": "False",
    "DO_NOT_TRACK": "1",
}.items():
    os.environ.setdefault(_k, _v)
DATA_DIR = PROJECT_ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
LOG_DIR = PROJECT_ROOT / "logs"

OLLAMA_HOST = "http://127.0.0.1:11434"

# Generator: 9B by default on the 16 GB MacBook Air; 4B as the fast fallback.
LLM_MODEL = "qwen3.5:9b"
LLM_FALLBACK_MODEL = "qwen3.5:4b"
EMBED_MODEL = "qwen3-embedding:0.6b"
# Plain local folder (not the HF hub cache), so loading never tries the network.
# Source: BAAI/bge-reranker-v2-m3 @ 953dc6f6, Apache-2.0 (see SOURCE.txt in the folder).
RERANK_MODEL = str(PROJECT_ROOT / "models" / "reranker" / "bge-reranker-v2-m3")

# Decoding: pinned for reproducibility under a fixed configuration.
LLM_OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192}

# How long Ollama keeps a model after a call. Short, because only one model
# fits comfortably next to the app on 16 GB.
KEEP_ALIVE = "2m"
