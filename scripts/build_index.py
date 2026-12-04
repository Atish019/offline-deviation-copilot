"""Chunk the SOPs and regulations and build the local index.

Run:  python -m scripts.build_index
"""

import json

from app import index, model_manager

if __name__ == "__main__":
    m = index.build()
    model_manager.unload_ollama_models()
    print(json.dumps(m, indent=2))
