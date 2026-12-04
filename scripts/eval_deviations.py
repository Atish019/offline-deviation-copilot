"""Evaluate the Deviation Co-pilot on the 18 hand-written new cases (eval/golden_deviations.jsonl).

Metric definitions (fixed before the first run, 2026-12-05):

- similar_case_precision_at_3: for cases with expected_similar set, the number of shown
  similar cases among the first 3 that carry the expected pattern/scenario label, divided by
  min(3, number of such cases in the history dated on or before the event). Labels come
  from the history's `_eval` block, read here for scoring only.
- novel_case_abstains: for cases with expected_similar = null, no similar case is shown AND
  the draft cites no non-standing SOP section as governing (or says no specific procedure).
- category_6m_macro_f1: the draft's most likely 6M category vs. the label, macro-F1 over the
  six categories present in the labels; compared with a majority-class baseline whose class
  is the most common category in the HISTORY (development data), not in the test labels.
- severity_suggestion_agreement: suggested severity (after the recurrence floor) == label.
- recurrence_rule_applied: over cases where the history really has a same-label event in the
  365 days before the event, the suggestion is at least Major.
- unsupported_claim_rate: share of summary claims, severity rationales and hypotheses that
  failed verification (no verified quote, value not in quote, identifier not in source, or
  for summary/rationale a support score below SUPPORT_MIN).
- governing_sop_hit: share of cases with gold SOP sections where at least one verified
  citation anywhere in the draft matches a gold section. Reported twice: counting all
  sections, and counting only sections found by search (not the always-provided ones).

Run:
  python -m scripts.eval_deviations                     # baseline (9B)
  python -m scripts.eval_deviations --model qwen3.5:4b
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from datetime import datetime, timezone

import yaml

from app import config, model_manager
from app.audit import AuditLog
from app.chunking import section_matches
from app.copilot import PROMPT_VERSION, SEVERITY_ORDER, SIX_M, audit_payload, build_contexts, draft_batch
from app.deviations import HISTORY_PATH, days_between, history_retriever, load_new_cases
from app.retrieve import Retriever

ROOT = config.PROJECT_ROOT
GOLDEN = ROOT / "eval" / "golden_deviations.jsonl"
CRITERIA = ROOT / "eval" / "acceptance_criteria.yaml"
RUNS = ROOT / "eval" / "runs"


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


def macro_f1(pairs: list[tuple[str, str]], classes: list[str]) -> float:
    f1s = []
    for c in classes:
        tp = sum(1 for p, g in pairs if p == c and g == c)
        fp = sum(1 for p, g in pairs if p == c and g != c)
        fn = sum(1 for p, g in pairs if p != c and g == c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return round(sum(f1s) / len(f1s), 3) if f1s else 0.0


def all_citations(r: dict) -> list[dict]:
    cits = [c for cl in r["summary"] for c in cl["citations"]]
    cits += r["severity_rationale"]["citations"] if r["severity_rationale"] else []
    cits += [c for h in r["hypotheses"] for c in h["evidence"]]
    cits += [c for cp in r["capa_ideas"] for c in cp["citations"]]
    cits += r["governing_sops"]
    return [c for c in cits if c.get("valid", c.get("source_ok") and c.get("quote_ok"))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.LLM_MODEL)
    p.add_argument("--limit", type=int, help="smoke test on the first N cases (not a real result)")
    args = p.parse_args()

    golden = {g["id"]: g for g in (json.loads(ln) for ln in GOLDEN.read_text().splitlines() if ln.strip())}
    cases = [c for c in load_new_cases() if c["id"] in golden][: args.limit or None]
    raw_history = [json.loads(ln) for ln in HISTORY_PATH.read_text().splitlines() if ln.strip()]
    label = {h["id"]: h["_eval"]["pattern"] or h["_eval"]["scenario"] for h in raw_history}  # scoring only
    majority = Counter(h["category_6m"] for h in raw_history).most_common(1)[0][0]

    sop_r, hist_r = Retriever(), history_retriever()
    t0 = time.perf_counter()
    contexts = build_contexts(cases, sop_r, hist_r)
    t1 = time.perf_counter()
    results = draft_batch(contexts, model=args.model, progress=True)
    t2 = time.perf_counter()
    model_manager.unload_ollama_models()

    name = ("smoke_" if args.limit else "") + "deviations_" + args.model.replace(":", "-").replace(".", "")
    out_dir = RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = AuditLog(out_dir / "audit.db")

    rows = []
    for case, r in zip(cases, results):
        r.audit = log.append("eval-harness", "deviation_draft",
                             audit_payload(r, model=args.model, index_version=sop_r.index_version))
        g = golden[case["id"]]
        exp = g["expected_similar"]
        relevant_all = [h for h in raw_history if exp and label[h["id"]] == exp
                        and days_between(h["date_occurred"], case["date_occurred"]) >= 0]
        truth_recurrent = any(days_between(h["date_occurred"], case["date_occurred"]) <= config.RECURRENCE_WINDOW_DAYS
                              for h in relevant_all)
        shown3 = r.similar_ids[:3]
        rows.append(r.to_dict() | {
            "golden": g,
            "shown_top3_labels": [label[i] for i in shown3],
            "relevant_in_history": len(relevant_all),
            "truth_recurrent": truth_recurrent,
        })
        print(f"  {case['id']}  {r.status:12} similar={shown3} recurrence={r.context.prior_in_window != []} "
              f"6M={r.category_6m} sev={r.severity_suggested} (label {g['severity']})", flush=True)

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    # ---- metrics ----
    drafted = [r for r in rows if r["status"] == "drafted"]
    with_exp = [r for r in rows if r["golden"]["expected_similar"]]
    novel = [r for r in rows if not r["golden"]["expected_similar"]]
    p_at_3 = [sum(lbl == r["golden"]["expected_similar"] for lbl in r["shown_top3_labels"]) /
              min(3, r["relevant_in_history"]) for r in with_exp if r["relevant_in_history"]]

    def standing(c: dict) -> bool:
        return (c["doc_id"], c["section"]) in set(config.STANDING_SECTIONS + config.RECURRENCE_SECTIONS)

    def novel_ok(r) -> bool:
        specific = [c for c in r["governing_sops"] if c["valid"] and not standing(c)]
        return not r["similar"] and (r["no_specific_procedure"] or not specific)

    def sop_hit(r, include_standing: bool) -> bool:
        return any(any(c["doc_id"] == d and section_matches(c["section"] or "", s) for d, s in r["golden"]["sops"])
                   for c in all_citations(r) if include_standing or not standing(c))

    labelled = [r for r in drafted if r["golden"]["category_6m"]]
    classes = sorted({r["golden"]["category_6m"] for r in labelled})
    verified = [ok for r in drafted for ok in
                ([c["supported"] for c in r["summary"]] +
                 ([r["severity_rationale"]["supported"]] if r["severity_rationale"] else []) +
                 [h["grounded"] for h in r["hypotheses"]])]
    recurrent = [r for r in rows if r["truth_recurrent"]]
    with_sops = [r for r in drafted if r["golden"]["sops"]]
    llm = [r["timings"]["llm"] for r in rows if "llm" in r["timings"]]

    metrics = {
        "similar_case_precision_at_3": round(sum(p_at_3) / len(p_at_3), 3) if p_at_3 else None,
        "novel_case_abstains": ratio(sum(novel_ok(r) for r in novel), len(novel)),
        "recurrence_detected_vs_history": ratio(sum(bool(r["recurrence_prior_ids"]) == r["truth_recurrent"]
                                                    for r in rows), len(rows)),
        "recurrence_rule_applied": ratio(sum(SEVERITY_ORDER.get(r["severity_suggested"] or "Minor", 0) >= 1
                                             for r in recurrent), len(recurrent)),
        "category_6m_macro_f1": macro_f1([(r["category_6m"], r["golden"]["category_6m"]) for r in labelled], classes),
        "category_6m_majority_baseline_f1": macro_f1([(majority, r["golden"]["category_6m"]) for r in labelled], classes),
        "category_6m_accuracy": ratio(sum(r["category_6m"] == r["golden"]["category_6m"] for r in labelled), len(labelled)),
        "severity_suggestion_agreement": ratio(sum(r["severity_suggested"] == r["golden"]["severity"] for r in drafted),
                                               len(drafted)),
        "unsupported_claim_rate": ratio(sum(not ok for ok in verified), len(verified)),
        "governing_sop_hit": ratio(sum(sop_hit(r, True) for r in with_sops), len(with_sops)),
        "governing_sop_hit_search_only": ratio(sum(sop_hit(r, False) for r in with_sops), len(with_sops)),
        "capa_retraining_flags": sum(bool(r["capa_flags"]) for r in rows),
        "schema_valid_after_one_retry": ratio(len(drafted), len(rows)),
        "llm_seconds_p50": pct(llm, 0.5),
        "llm_seconds_p95": pct(llm, 0.95),
    }
    crit = yaml.safe_load(CRITERIA.read_text())
    rules = {**crit["deviations"], "schema_valid_after_one_retry": crit["all_tasks"]["schema_valid_after_one_retry"]}
    verdicts = {k: check(v, rules.get(k, "report")) for k, v in metrics.items()}
    ok, _ = log.verify()
    summary = {
        "model": args.model, "runtime": model_manager.runtime_info(args.model), "prompt_version": PROMPT_VERSION,
        "index_version": sop_r.index_version, "majority_class_from_history": majority,
        "thresholds": {"similar_min": config.SIMILAR_MIN, "evidence_min_rerank": config.EVIDENCE_MIN_RERANK,
                       "support_min": config.SUPPORT_MIN},
        "cases": len(rows), "metrics": metrics, "verdicts": verdicts,
        "stage_seconds": {"retrieve_and_rerank": round(t1 - t0, 1), "draft_and_support": round(t2 - t1, 1)},
        "audit_chain_intact": ok, "audit_head_hash": log.head(), "smoke_test": bool(args.limit),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n== deviations  ({args.model}, prompt {PROMPT_VERSION})")
    for k, v in metrics.items():
        print(f"   {k:34} {str(v):8} {rules.get(k, 'report'):10} {verdicts[k]}")
    print(f"   stages (s): {summary['stage_seconds']}   audit chain intact: {ok}")
    print(f"   -> {out_dir.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
