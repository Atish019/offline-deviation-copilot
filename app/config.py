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

# --- Corpus and index ---
SOP_DIR = DATA_DIR / "sops"
REGULATION_DIR = DATA_DIR / "regulations"
CHUNK_MAX_CHARS = 1800          # long regulation sections are split at paragraph breaks

# --- Retrieval ---
# qwen3-embedding expects an instruction on the query side only.
QUERY_INSTRUCTION = (
    "Given a question from a pharmaceutical QA investigator, "
    "retrieve the SOP or GMP regulation passage that answers it"
)
CANDIDATES_PER_RETRIEVER = 20   # dense and BM25 each
RRF_K = 60                      # standard reciprocal-rank-fusion constant
RERANK_POOL = 12                # fused candidates sent to the cross-encoder
TOP_K = 5                       # passages given to the LLM
# Evidence gate: if the best reranker score is below this, abstain without calling
# the LLM. Fixed before the first evaluation run, not tuned on the golden set.
EVIDENCE_MIN_RERANK = 0.10
MIN_QUOTE_CHARS = 8             # a citation quote shorter than this proves nothing
# Claim support: the cross-encoder's own decision point (sigmoid 0.5 = "more likely
# relevant than not"). Chosen as the model's natural boundary, not tuned on results.
SUPPORT_MIN = 0.5

# --- Similar past deviations ---
SIMILAR_TOP_K = 5               # past cases shown to the model and the investigator
# Similarity thresholds (cross-encoder score), set by scripts/calibrate_similarity.py on
# development data only; see eval/calibration_similarity.json.
SIMILAR_MIN = 0.75              # "similar": precision 0.855, recall 0.779 on the rewrites
# Shown as "possible matches" only when no case reaches SIMILAR_MIN. Never acted on in code:
# no recurrence floor, no linked sections.
SIMILAR_POSSIBLE_MIN = 0.50     # recall 0.926, precision 0.677 on the rewrites
RECURRENCE_WINDOW_DAYS = 365    # SOP-QA-001 section 6.6: previous 12 months
# Sections that govern every deviation, given to the model whatever the search finds:
# classification definitions and the recurrence rule. The CAPA rule for recurring causes is
# added when the recurrence check fires. The evaluation reports the governing-SOP hit with and
# without them.
STANDING_SECTIONS = [("SOP-QA-001", "6.3"), ("SOP-QA-001", "6.6")]
RECURRENCE_SECTIONS = [("SOP-QA-002", "6.4")]

# --- Audit trail ---
AUDIT_DB = LOG_DIR / "audit.db"
