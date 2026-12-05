"""Bill of materials: everything the system runs on, pinned and hashed, written to bom.json.

AmpleLogic's "dependency test" (Local AI Foundry, Part 1): ship a list of every model, runtime and
package with versions, licences and digests, so the installation can be reproduced and audited.

Needs the Ollama server running (scripts/start_ollama.sh). No network access.
Run:  source scripts/env.sh && python -m scripts.make_bom
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import ollama

from app import config, index
from app.copilot import PROMPT_VERSION as DEV_PROMPT
from app.qa import PROMPT_VERSION as QA_PROMPT

ROOT = config.PROJECT_ROOT
OUT = ROOT / "bom.json"

# Licences and sources of the models (from their model cards; the digests below pin the exact weights).
MODEL_INFO = {
    config.LLM_MODEL: {"role": "generator (default)", "licence": "Apache-2.0", "source": "Qwen/Qwen3.5-9B via Ollama library"},
    config.LLM_FALLBACK_MODEL: {"role": "generator (fallback)", "licence": "Apache-2.0", "source": "Qwen/Qwen3.5-4B via Ollama library"},
    config.EMBED_MODEL: {"role": "embeddings", "licence": "Apache-2.0", "source": "Qwen/Qwen3-Embedding-0.6B via Ollama library"},
}


RERANKER_SOURCE = "BAAI/bge-reranker-v2-m3 @ 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e (Apache-2.0)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str]) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT))


def package_licence(dist: metadata.Distribution) -> str | None:
    m = dist.metadata
    if m.get("License-Expression"):
        return m["License-Expression"]
    classifiers = [c.split(" :: ")[-1] for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    if classifiers:
        return "; ".join(classifiers)
    lic = (m.get("License") or "").strip()
    return lic.splitlines()[0][:80] if lic else None


def main() -> None:
    client = ollama.Client(host=config.OLLAMA_HOST)
    listed = {m.model: m for m in client.list().models}
    models = []
    for name, info in MODEL_INFO.items():
        m = listed.get(name)
        models.append({"name": name, **info, "runtime": "ollama",
                       "digest": m.digest if m else None,
                       "size_bytes": m.size if m else None,
                       "quantization": getattr(getattr(m, "details", None), "quantization_level", None) if m else None,
                       "present": m is not None})

    rr_dir = Path(config.RERANK_MODEL)
    models.append({"name": rr_dir.name, "role": "reranker and claim-support check", "licence": "Apache-2.0",
                   "runtime": "sentence-transformers (local folder, loaded offline)",
                   "source": RERANKER_SOURCE,
                   "files": {f.name: sha256(f) for f in sorted(rr_dir.iterdir()) if f.is_file() and f.name != "SOURCE.txt"}})

    packages = sorted(({"name": d.metadata["Name"], "version": d.version, "licence": package_licence(d)}
                       for d in metadata.distributions()), key=lambda p: p["name"].lower())

    data_files = sorted([*ROOT.glob("data/sops/*.md"), *ROOT.glob("data/regulations/*.md"),
                         *ROOT.glob("data/deviations/*.jsonl"), *ROOT.glob("data/deviations/*.json")])
    eval_files = sorted([*ROOT.glob("eval/*.jsonl"), *ROOT.glob("eval/*.yaml"), ROOT / "eval/frozen_sha256.txt"])
    wheels = sorted((ROOT / "wheels").glob("*"))
    man = index.manifest()

    bom = {
        "bom_format": "deviation-copilot BOM v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": run(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "note": "All company data is synthetic. Model weights and packages are pinned by digest/version below.",
        "machine": {"os": f"macOS {platform.mac_ver()[0]}", "arch": platform.machine(),
                    "cpu": run(["sysctl", "-n", "machdep.cpu.brand_string"]),
                    "memory_gb": round(int(run(["sysctl", "-n", "hw.memsize"]) or 0) / 2**30)},
        "runtimes": {"python": platform.python_version(), "python_executable": rel(Path(sys.executable)) if
                     str(sys.executable).startswith(str(ROOT)) else sys.executable,
                     "ollama": (run(["ollama", "--version"]) or "").split()[-1] or None,
                     "uv": run(["uv", "--version"])},
        "models": models,
        "configuration": {"llm_options": config.LLM_OPTIONS, "keep_alive": config.KEEP_ALIVE,
                          "qa_prompt": QA_PROMPT, "deviation_prompt": DEV_PROMPT,
                          "thresholds": {"evidence_min_rerank": config.EVIDENCE_MIN_RERANK,
                                         "support_min": config.SUPPORT_MIN,
                                         "similar_min": config.SIMILAR_MIN,
                                         "similar_possible_min": config.SIMILAR_POSSIBLE_MIN,
                                         "recurrence_window_days": config.RECURRENCE_WINDOW_DAYS}},
        "index": {k: man.get(k) for k in ("index_version", "embed_model", "built_at", "chunks",
                                          "effective_chunks", "history_records")},
        "python_packages": {"lock_file": "requirements.lock", "lock_sha256": sha256(ROOT / "requirements.lock"),
                            "offline_wheels": len(wheels),
                            "installed": packages},
        "data_sha256": {rel(p): sha256(p) for p in data_files},
        "eval_sha256": {rel(p): sha256(p) for p in eval_files if p.exists()},
    }
    missing = [m["name"] for m in models if m.get("present") is False]
    OUT.write_text(json.dumps(bom, indent=2) + "\n")
    print(f"wrote {rel(OUT)}: {len(models)} models, {len(packages)} packages, "
          f"{len(bom['data_sha256'])} data files, {len(bom['eval_sha256'])} eval files")
    if missing:
        sys.exit(f"MISSING in Ollama: {missing}")


if __name__ == "__main__":
    main()
