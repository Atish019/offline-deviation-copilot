"""Evaluate cited SOP Q&A against the golden sets and the frozen acceptance criteria.

Two question sets, reported separately:
  main     eval/golden_sop_qa.jsonl          (frozen 2026-12-04, before the first run)
  holdout  eval/golden_sop_qa_holdout.jsonl  (written after run 1, before the fixes were
                                              evaluated; never used to tune anything)

Stages run over all questions, so each model loads once per stage:
  embed + search -> rerank -> LLM drafts -> claim support check (cross-encoder)

Run:
  python -m scripts.eval_sop_qa                    # baseline configuration, both sets
  python -m scripts.eval_sop_qa --config small_model
  python -m scripts.eval_sop_qa --all              # all four configurations
  python -m scripts.eval_sop_qa --limit 3          # smoke test only

Writes eval/runs/<timestamp>_<config>/ with results.jsonl, summary.json and audit.db.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import yaml

from app import config, model_manager
from app.audit import AuditLog
from app.chunking import section_matches
from app.qa import PROMPT_VERSION, audit_payload, finish_batch
from app.retrieve import Retriever

ROOT = config.PROJECT_ROOT
SETS = {"main": ROOT / "eval" / "golden_sop_qa.jsonl",
        "holdout": ROOT / "eval" / "golden_sop_qa_holdout.jsonl"}
CRITERIA = ROOT / "eval" / "acceptance_criteria.yaml"
RUNS = ROOT / "eval" / "runs"


def is_gold(doc_id: str | None, section: str | None, gold: list[list[str]]) -> bool:
    return bool(doc_id) and any(doc_id == d and section_matches(section or "", s) for d, s in gold)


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
    ok = {">=": value >= float(target), "<=": value <= float(target),
          "==": abs(value - float(target)) < 1e-9}[op]
    return "PASS" if ok else "FAIL"


def metrics_for(rows: list[dict]) -> dict:
    ans = [r for r in rows if r["golden"]["answerable"]]
    unans = [r for r in rows if not r["golden"]["answerable"]]
    traps = [r for r in ans if r["golden"].get("version_trap")]
    claims = [cl for r in rows if r["status"] != "abstained_model" for cl in r["claims"]]
    cites = [c for cl in claims for c in cl["citations"]]
    src_ok = [c for c in cites if c["source_ok"]]
    called_llm = [r for r in rows if r["status"] != "abstained_gate"]

    def cites_gold(r) -> bool:
        return any(c["valid"] and is_gold(c["doc_id"], c["section"], r["golden"]["gold"])
                   for cl in r["claims"] if cl["supported"] for c in cl["citations"])

    def trap_ok(r) -> bool:
        superseded = any(c["doc_status"] != "Effective" for cl in r["claims"] for c in cl["citations"]
                         if c["source_ok"])
        bad_text = any(b.lower() in r["answer"].lower() for b in r["golden"].get("must_not_include", []))
        return not superseded and not bad_text

    llm_times = [r["timings"]["llm"] for r in rows if "llm" in r["timings"]]
    return {
        "retrieval_hit_at_5": ratio(sum(r["gold_rank"] is not None for r in ans), len(ans)),
        "mrr": round(sum(1 / r["gold_rank"] for r in ans if r["gold_rank"]) / len(ans), 3) if ans else None,
        "citation_validity": ratio(len(src_ok), len(cites)),
        "quote_match_rate": ratio(sum(c["quote_ok"] for c in src_ok), len(src_ok)),
        "reattributed_citations": sum(c["reattributed"] for c in cites),
        "unsupported_claim_rate": ratio(sum(not cl["supported"] for cl in claims), len(claims)),
        # the same drops, split by cause: history drops are policy, the rest are model errors caught
        "dropped_history_policy": sum("revision history" in cl["reason"] for cl in claims),
        "dropped_no_verified_quote": sum(cl["reason"] == "no verified quote" for cl in claims),
        "dropped_number_mismatch": sum("number" in cl["reason"] for cl in claims),
        "dropped_not_supported": sum("do not support" in cl["reason"] for cl in claims),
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


def run(cfg: dict, set_names: list[str], limit: int | None = None) -> dict:
    golden = []
    for name in set_names:
        items = [json.loads(ln) for ln in SETS[name].read_text().splitlines() if ln.strip()]
        if limit:  # smoke test only: a few answerable + one unanswerable
            items = [g for g in items if g["answerable"]][:limit] + [g for g in items if not g["answerable"]][:1]
        golden += [g | {"_set": name} for g in items]
    questions = [g["question"] for g in golden]
    model = cfg["llm"]

    retriever = Retriever(use_bm25=cfg["bm25"], use_reranker=cfg["reranker"])
    t0 = time.perf_counter()
    cands = retriever.candidates(questions)
    t1 = time.perf_counter()
    hits_all = retriever.rerank(questions, cands)
    t2 = time.perf_counter()
    print(f"  retrieval done for {len(questions)} questions; drafting answers with {model}", flush=True)
    results = finish_batch(questions, hits_all, use_reranker=cfg["reranker"], model=model, progress=True)
    print("  drafts done; support check done" + " " * 20, flush=True)
    t3 = time.perf_counter()
    model_manager.unload_ollama_models()

    out_dir = RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{cfg['name']}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = AuditLog(out_dir / "audit.db")
    retrieval = {"bm25": cfg["bm25"], "reranker": cfg["reranker"], "top_k": config.TOP_K}

    rows = []
    for g, hits, r in zip(golden, hits_all, results):
        r.audit = log.append("eval-harness", "sop_qa",
                             audit_payload(r, model=model, index_version=retriever.index_version,
                                           retrieval=retrieval) | {"golden_id": g["id"]})
        gold_rank = next((i for i, h in enumerate(hits, 1)
                          if g.get("gold") and is_gold(h.chunk.doc_id, h.chunk.section, g["gold"])), None)
        rows.append({"id": g["id"], "set": g["_set"], "golden": g, "gold_rank": gold_rank, **r.to_dict()})
        dropped = sum(not cl.supported for cl in r.claims)
        print(f"  {g['id']:6} {r.status:21} gold_rank={gold_rank}  claims={len(r.claims)} "
              f"dropped={dropped}", flush=True)

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    crit = yaml.safe_load(CRITERIA.read_text())
    rules = {**crit["sop_qa"]["answerable"], **crit["sop_qa"]["version_traps"],
             **crit["sop_qa"]["unanswerable"],
             "schema_valid_after_one_retry": crit["all_tasks"]["schema_valid_after_one_retry"]}
    ok, _ = log.verify()
    summary = {
        "config": cfg,
        "prompt_version": PROMPT_VERSION,
        "index_version": retriever.index_version,
        "runtime": model_manager.runtime_info(model),
        "thresholds": {"evidence_min_rerank": config.EVIDENCE_MIN_RERANK, "support_min": config.SUPPORT_MIN},
        "stage_seconds": {"embed_search": round(t1 - t0, 1), "rerank": round(t2 - t1, 1),
                          "answer_and_support": round(t3 - t2, 1)},
        "audit_chain_intact": ok,
        "audit_head_hash": log.head(),
        "criteria_frozen_on": str(crit.get("frozen_on")),
        "smoke_test": bool(limit),
        "sets": {},
    }
    print(f"\n== {cfg['name']}  ({model}, bm25={cfg['bm25']}, reranker={cfg['reranker']}, prompt {PROMPT_VERSION})")
    for name in set_names:
        sub = [r for r in rows if r["set"] == name]
        m = metrics_for(sub)
        verdicts = {k: check(v, rules.get(k, "report")) for k, v in m.items()}
        summary["sets"][name] = {
            "questions": len(sub),
            "status_counts": {s: sum(r["status"] == s for r in sub) for s in sorted({r["status"] for r in sub})},
            "metrics": m, "verdicts": verdicts,
        }
        print(f"-- {name} ({len(sub)} questions)")
        for k, v in m.items():
            print(f"   {k:32} {str(v):8} {rules.get(k, 'report'):10} {verdicts[k]}")
        print(f"   status: {summary['sets'][name]['status_counts']}")
    print(f"   stages (s): {summary['stage_seconds']}   audit chain intact: {ok}")
    print(f"   -> {out_dir.relative_to(ROOT)}")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="baseline")
    p.add_argument("--all", action="store_true")
    p.add_argument("--set", choices=["main", "holdout", "both"], default="both")
    p.add_argument("--limit", type=int, help="smoke test on a few questions (not a real result)")
    args = p.parse_args()
    configs = yaml.safe_load(CRITERIA.read_text())["configurations_to_compare"]
    chosen = configs if args.all else [c for c in configs if c["name"] == args.config]
    if not chosen:
        raise SystemExit(f"unknown config {args.config}; choose from {[c['name'] for c in configs]}")
    set_names = ["main", "holdout"] if args.set == "both" else [args.set]
    for cfg in chosen:
        run(cfg if not args.limit else cfg | {"name": cfg["name"] + "_smoke"}, set_names, args.limit)


if __name__ == "__main__":
    main()
