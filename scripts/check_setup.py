"""Setup check: models present, sequential loading works, everything stays in the project.

Run:  source scripts/env.sh && python -m scripts.check_setup
"""

import os
import sys
import time

from app import config, model_manager as mm


def step(title: str) -> None:
    print(f"\n== {title}")


def show_loaded() -> list[str]:
    loaded = mm.loaded_ollama_models()
    print(f"   loaded in Ollama now: {loaded or 'none'}")
    return loaded


ok = True

step("Python / env")
print(f"   python {sys.version.split()[0]} at {sys.executable}")
for k in ("OLLAMA_MODELS", "HF_HOME", "HF_HUB_OFFLINE", "OLLAMA_MAX_LOADED_MODELS"):
    print(f"   {k}={os.environ.get(k)}")

step("Ollama models on disk")
names = [m.model for m in mm._client.list().models]
for n in names:
    print(f"   {n}")
for need in (config.LLM_MODEL, config.LLM_FALLBACK_MODEL, config.EMBED_MODEL):
    if need not in names:
        print(f"   MISSING {need}")
        ok = False

step("1. Embedding model")
t = time.time()
vec = mm.embed(["Tablet weight variation observed on compression machine C-02."])[0]
print(f"   dim={len(vec)}  {time.time() - t:.1f}s")
ok &= show_loaded() == [config.EMBED_MODEL]

for model in (config.LLM_FALLBACK_MODEL, config.LLM_MODEL):
    step(f"2. Generator {model}")
    t = time.time()
    resp = mm._client.chat(
        model=model,
        messages=[{"role": "user", "content": "In one sentence: what is a CAPA in pharma GMP?"}],
        options=config.LLM_OPTIONS,
        keep_alive=config.KEEP_ALIVE,
        think=False,
    )
    tps = resp.eval_count / (resp.eval_duration / 1e9) if resp.eval_duration else 0
    print(f"   answer: {resp.message.content.strip()[:200]}")
    print(f"   load {resp.load_duration / 1e9:.1f}s, total {time.time() - t:.1f}s, {tps:.1f} tok/s")
    ok &= show_loaded() == [model]

step("3. JSON schema output (9B)")
schema = {
    "type": "object",
    "properties": {"severity": {"type": "string", "enum": ["minor", "major", "critical"]}, "reason": {"type": "string"}},
    "required": ["severity", "reason"],
}
out = mm.chat(
    [{"role": "user", "content": "Classify: one tablet in a batch of 200,000 had a minor print smudge, no impact on quality."}],
    schema=schema,
)
print(f"   {out}")

step("4. Reranker (Ollama models evicted first)")
t = time.time()
with mm.reranker() as rr:
    print(f"   Ollama during rerank: {mm.loaded_ollama_models() or 'none'}")
    ok &= mm.loaded_ollama_models() == []
    scores = rr.predict([
        ("How long can granulated blend be held?", "Granulated blend hold time shall not exceed 72 hours."),
        ("How long can granulated blend be held?", "Visitors must sign the logbook at reception."),
    ])
    print(f"   scores relevant={scores[0]:.3f} irrelevant={scores[1]:.3f}  {time.time() - t:.1f}s")
    ok &= scores[0] > scores[1]
print("   reranker released")

print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
