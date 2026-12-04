"""Evaluate cited SOP Q&A against eval/golden_sop_qa.jsonl and the frozen acceptance criteria.

Stages run over the whole question set, so each model loads once per stage:
  embed + search (embedding model)  ->  rerank (cross-encoder, Ollama emptied)  ->  answer (LLM)

Run:
  python -m scripts.eval_sop_qa                    # baseline configuration
  python -m scripts.eval_sop_qa --config small_model
  python -m scripts.eval_sop_qa --all              # all four configurations

Writes eval/runs/<timestamp>_<config>/ with results.jsonl, summary.json and audit.db.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import yaml

from app import config, model_manager
from app.audit import AuditLog
from app.chunking import section_matches
from app.qa import PROMPT_VERSION, audit_payload, finish
from app.retrieve import Retriever

ROOT = config.PROJECT_ROOT
GOLDEN = ROOT / "eval" / "golden_sop_qa.jsonl"
CRITERIA = ROOT / "eval" / "acceptance_criteria.yaml"
RUNS = ROOT / "eval" / "runs"


def is_gold(hit, gold: list[list[str]]) -> bool:
    return any(hit.chunk.doc_id == d and section_matches(hit.chunk.section, s) for d, s in gold)


def facts_present(answer: str, must_include: list[str]) -> bool:
    a = answer.lower()
    return all(any(alt.lower() in a for alt in group.split("|")) for group in must_include)


def ratio(num: int, den: int) -> float | None:
    return round(num / den, 3) if den else None


def pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    return round(values[min(len(values) - 1, int(round(q * (len(values) - 1))))], 2)


def check(value, rule: str) -> str:
    if rule == "report" or value is None:
        return "report"
    op, target = rule.split()
    target = float(target)
    ok = {">=": value >= target, "<=": value <= target, "==": abs(value - target) < 1e-9}[op]
    return "PASS" if ok else "FAIL"


def run(cfg: dict, limit: int | None = None) -> dict:
    golden = [json.loads(line) for line in GOLDEN.read_text().splitlines() if line.strip()]
    if limit:  # smoke test only: a few answerable + one unanswerable
        golden = [g for g in golden if g["answerable"]][:limit] + [g for g in golden if not g["answerable"]][:1]
    questions = [g["question"] for g in golden]
    model = cfg["llm"]

    retriever = Retriever(use_bm25=cfg["bm25"], use_reranker=cfg["reranker"])
    t0 = time.perf_counter()
    cands = retriever.candidates(questions)
    t1 = time.perf_counter()
    hits_all = retriever.rerank(questions, cands)
    t2 = time.perf_counter()

    out_dir = RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{cfg['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = AuditLog(out_dir / "audit.db")
    retrieval = {"bm25": cfg["bm25"], "reranker": cfg["reranker"], "top_k": config.TOP_K,
                 "evidence_min_rerank": config.EVIDENCE_MIN_RERANK}

    rows = []
    for g, hits in zip(golden, hits_all):
        r = finish(g["question"], hits, use_reranker=cfg["reranker"], model=model)
        r.audit = log.append("eval-harness", "sop_qa",
                             audit_payload(r, model=model, index_version=retriever.index_version,
                                           retrieval=retrieval) | {"golden_id": g["id"]})
        gold_rank = next((i for i, h in enumerate(hits, 1) if g.get("gold") and is_gold(h, g["gold"])), None)
        rows.append({"id": g["id"], "golden": g, "gold_rank": gold_rank, **r.to_dict()})
        print(f"  {g['id']:6} {r.status:21} gold_rank={gold_rank}  "
              f"cites={sum(c.valid for c in r.citations)}/{len(r.citations)}", flush=True)
    t3 = time.perf_counter()
    model_manager.unload_ollama_models()

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- metrics ----
    ans = [r for r in rows if r["golden"]["answerable"]]
    unans = [r for r in rows if not r["golden"]["answerable"]]
    traps = [r for r in ans if r["golden"].get("version_trap")]
    cites = [c for r in rows for c in r["citations"]]
    cites_src_ok = [c for c in cites if c["source_ok"]]
    called_llm = [r for r in rows if r["status"] != "abstained_gate"]

    def cites_gold(r) -> bool:
        return any(c["valid"] and any(c["doc_id"] == d and section_matches(c["section"], s)
                                      for d, s in r["golden"]["gold"]) for c in r["citations"])

    def trap_ok(r) -> bool:
        superseded_cited = any(c["doc_status"] != "Effective" for c in r["citations"] if c["source_ok"])
        bad_text = any(b.lower() in r["answer"].lower() for b in r["golden"].get("must_not_include", []))
        return not superseded_cited and not bad_text

    llm_times = [r["timings"]["llm"] for r in rows if "llm" in r["timings"]]
    metrics = {
        "retrieval_hit_at_5": ratio(sum(r["gold_rank"] is not None for r in ans), len(ans)),
        "mrr": round(sum(1 / r["gold_rank"] for r in ans if r["gold_rank"]) / len(ans), 3),
        "citation_validity": ratio(len(cites_src_ok), len(cites)),
        "quote_match_rate": ratio(sum(c["quote_ok"] for c in cites_src_ok), len(cites_src_ok)),
        "required_facts_present": ratio(
            sum(r["status"] == "answered" and facts_present(r["answer"], r["golden"]["must_include"])
                for r in ans), len(ans)),
        "answerable_false_abstention": ratio(sum(r["status"] != "answered" for r in ans), len(ans)),
        "cited_a_gold_section": ratio(sum(cites_gold(r) for r in ans), len(ans)),
        "cites_effective_version_only": ratio(sum(trap_ok(r) for r in traps), len(traps)),
        "correct_abstention": ratio(sum(r["status"] != "answered" for r in unans), len(unans)),
        "schema_valid_after_one_retry": ratio(sum(r["status"] != "schema_error" for r in called_llm),
                                              len(called_llm)),
        "llm_seconds_p50": pct(llm_times, 0.5),
        "llm_seconds_p95": pct(llm_times, 0.95),
    }
    crit = yaml.safe_load(CRITERIA.read_text())
    rules = {**crit["sop_qa"]["answerable"], **crit["sop_qa"]["version_traps"],
             **crit["sop_qa"]["unanswerable"],
             "schema_valid_after_one_retry": crit["all_tasks"]["schema_valid_after_one_retry"]}
    verdicts = {k: check(v, rules.get(k, "report")) for k, v in metrics.items()}
    ok, _ = log.verify()

    summary = {
        "config": cfg,
        "prompt_version": PROMPT_VERSION,
        "index_version": retriever.index_version,
        "questions": len(rows),
        "status_counts": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
        "metrics": metrics,
        "verdicts": verdicts,
        "stage_seconds": {"embed_search": round(t1 - t0, 1), "rerank": round(t2 - t1, 1),
                          "answer": round(t3 - t2, 1)},
        "audit_chain_intact": ok,
        "audit_head_hash": log.head(),
        "criteria_frozen_on": str(crit.get("frozen_on")),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\n== {cfg['name']}  ({model}, bm25={cfg['bm25']}, reranker={cfg['reranker']})")
    for k, v in metrics.items():
        print(f"   {k:32} {str(v):8} {rules.get(k, 'report'):10} {verdicts[k]}")
    print(f"   status: {summary['status_counts']}")
    print(f"   stages (s): {summary['stage_seconds']}   audit chain intact: {ok}")
    print(f"   -> {out_dir.relative_to(ROOT)}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline")
    p.add_argument("--all", action="store_true")
    p.add_argument("--limit", type=int, help="smoke test on a few questions (not a real result)")
    args = p.parse_args()
    configs = yaml.safe_load(CRITERIA.read_text())["configurations_to_compare"]
    chosen = configs if args.all else [c for c in configs if c["name"] == args.config]
    if not chosen:
        raise SystemExit(f"unknown config {args.config}; choose from {[c['name'] for c in configs]}")
    for cfg in chosen:
        run(cfg if not args.limit else cfg | {"name": cfg["name"] + "_smoke"}, args.limit)


if __name__ == "__main__":
    main()
