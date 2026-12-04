# Source this before anything else:  source scripts/env.sh
# Keeps every model, cache and Python file inside this project folder,
# and makes Ollama hold only ONE model in memory at a time (16 GB MacBook Air).

export PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/.." && pwd)"

# --- Ollama: models stored in the project, sequential loading ---
export OLLAMA_MODELS="$PROJECT_ROOT/models/ollama"
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_MAX_LOADED_MODELS=1   # never two models in RAM together
export OLLAMA_NUM_PARALLEL=1        # one request at a time
export OLLAMA_KEEP_ALIVE="5m"       # unload an idle model after 5 minutes
export OLLAMA_FLASH_ATTENTION=1

# --- Hugging Face / Python caches inside the project ---
export HF_HOME="$PROJECT_ROOT/models/hf"
export SENTENCE_TRANSFORMERS_HOME="$PROJECT_ROOT/models/hf"
export UV_PYTHON_INSTALL_DIR="$PROJECT_ROOT/python"
export UV_CACHE_DIR="$PROJECT_ROOT/.uv-cache"

# --- Offline + no telemetry (turn HF offline flags off only while prefetching) ---
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_HUB_DISABLE_TELEMETRY=1
export ANONYMIZED_TELEMETRY=False
export GRADIO_ANALYTICS_ENABLED=False
export DO_NOT_TRACK=1

