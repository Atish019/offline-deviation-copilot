"""Evaluate the Deviation Co-pilot on the hand-written new cases.

Sets: main = 18 cases (eval/golden_deviations.jsonl); holdout = 8 cases
(eval/golden_deviations_holdout.jsonl), written and frozen after the first evaluation and
before any change made in response to it (see eval/CHANGELOG.md, change 4); holdout2 = 8 cases
(eval/golden_deviations_holdout2.jsonl), written and frozen after run 4, before change 5.

Metric definitions (fixed before the first run, 2026-12-05):

- similar_case_precision_at_3: for cases with expected_similar set, the number of shown
  past cases (confirmed similar, or since change 5 possible matches when none is confirmed)
  among the first 3 that carry the expected pattern/scenario label, divided by
  min(3, number of such cases in the history dated on or before the event). Labels come
  from the history's `_eval` block, read here for scoring only.
- novel_case_abstains: for cases with expected_similar = null, no similar case is shown AND
  the draft cites no non-standing SOP section as governing (or says no specific procedure).
  Regulations are not SOP sections: since change 4 they are reported apart
  ("applicable_regulations") and do not count here.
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
  citation anywhere in the draft matches a gold section. Reported three ways: counting all
  sections; without the always-provided ones; and (search_only) also without the sections
  added because QA linked them in a shown past case (change 5).

Run:
  python -m scripts.eval_deviations                     # baseline (9B), all three sets
  python -m scripts.eval_deviations --model qwen3.5:4b
  python -m scripts.eval_deviations --set holdout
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
from app.deviations import HISTORY_PATH, days_between, governing_retriever, history_retriever, load_new_cases

ROOT = config.PROJECT_ROOT
GOLDEN = {"main": ROOT / "eval" / "golden_deviations.jsonl",
          "holdout": ROOT / "eval" / "golden_deviations_holdout.jsonl",
          "holdout2": ROOT / "eval" / "golden_deviations_holdout2.jsonl"}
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
    cits += r["governing_sops"] + r.get("applicable_regulations", [])
    return [c for c in cits if c.get("valid", c.get("source_ok") and c.get("quote_ok"))]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=config.LLM_MODEL)
    p.add_argument("--set", choices=[*GOLDEN, "all"], default="all")
    p.add_argument("--limit", type=int, help="smoke test on the first N cases of each set (not a real result)")
    args = p.parse_args()

    sets = list(GOLDEN) if args.set == "all" else [args.set]
    golden, set_of, cases = {}, {}, []
    for name in sets:
        g_set = {g["id"]: g for g in (json.loads(ln) for ln in GOLDEN[name].read_text().splitlines() if ln.strip())}
        golden |= g_set
        picked = [c for c in load_new_cases(name) if c["id"] in g_set][: args.limit or None]
        cases += picked
        set_of |= {c["id"]: name for c in picked}
    raw_history = [json.loads(ln) for ln in HISTORY_PATH.read_text().splitlines() if ln.strip()]
    label = {h["id"]: h["_eval"]["pattern"] or h["_eval"]["scenario"] for h in raw_history}  # scoring only
    majority = Counter(h["category_6m"] for h in raw_history).most_common(1)[0][0]

    sop_r, hist_r = governing_retriever(), history_retriever()
    t0 = time.perf_counter()
    contexts = build_contexts(cases, sop_r, hist_r)
    t1 = time.perf_counter()
    results = draft_batch(contexts, model=args.model, progress=True)
    t2 = time.perf_counter()
    model_manager.unload_ollama_models()

    run_name = ("smoke_" if args.limit else "") + "deviations_" + args.model.replace(":", "-").replace(".", "")
    out_dir = RUNS / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{run_name}"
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
        shown3 = r.shown_ids[:3]
        rows.append(r.to_dict() | {
            "set": set_of[case["id"]],
            "golden": g,
            "shown_top3_labels": [label[i] for i in shown3],
            "relevant_in_history": len(relevant_all),
            "truth_recurrent": truth_recurrent,
        })
        tag = "similar" if r.similar_ids else ("possible" if r.shown_ids else "similar")
        print(f"  {case['id']}  {r.status:12} {tag}={shown3} recurrence={r.context.prior_in_window != []} "
              f"6M={r.category_6m} sev={r.severity_suggested} (label {g['severity']})", flush=True)

    with (out_dir / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    crit = yaml.safe_load(CRITERIA.read_text())
    rules = {**crit["deviations"], "schema_valid_after_one_retry": crit["all_tasks"]["schema_valid_after_one_retry"]}
    per_set = {}
    for name in sets:
        metrics = compute([r for r in rows if r["set"] == name], majority)
        per_set[name] = {"cases": sum(r["set"] == name for r in rows), "metrics": metrics,
                         "verdicts": {k: check(v, rules.get(k, "report")) for k, v in metrics.items()}}
    ok, _ = log.verify()
    summary = {
        "model": args.model, "runtime": model_manager.runtime_info(args.model), "prompt_version": PROMPT_VERSION,
        "index_version": sop_r.index_version, "majority_class_from_history": majority,
        "thresholds": {"similar_min": config.SIMILAR_MIN, "similar_possible_min": config.SIMILAR_POSSIBLE_MIN, "evidence_min_rerank": config.EVIDENCE_MIN_RERANK,
                       "support_min": config.SUPPORT_MIN},
        "sets": per_set,
        "stage_seconds": {"retrieve_and_rerank": round(t1 - t0, 1), "draft_and_support": round(t2 - t1, 1)},
        "audit_chain_intact": ok, "audit_head_hash": log.head(), "smoke_test": bool(args.limit),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n== deviations  ({args.model}, prompt {PROMPT_VERSION}, similar_min {config.SIMILAR_MIN})")
    for name, res in per_set.items():
        print(f"-- {name} ({res['cases']} cases)")
        for k, v in res["metrics"].items():
            print(f"   {k:34} {str(v):8} {rules.get(k, 'report'):10} {res['verdicts'][k]}")
    print(f"   stages (s): {summary['stage_seconds']}   audit chain intact: {ok}")
    print(f"   -> {out_dir.relative_to(ROOT)}")


def standing(c: dict) -> bool:
    return (c["doc_id"], c["section"]) in set(config.STANDING_SECTIONS + config.RECURRENCE_SECTIONS)


def compute(rows: list[dict], majority: str) -> dict:
    drafted = [r for r in rows if r["status"] == "drafted"]
    with_exp = [r for r in rows if r["golden"]["expected_similar"]]
    novel = [r for r in rows if not r["golden"]["expected_similar"]]
    p_at_3 = [sum(lbl == r["golden"]["expected_similar"] for lbl in r["shown_top3_labels"]) /
              min(3, r["relevant_in_history"]) for r in with_exp if r["relevant_in_history"]]

    def novel_ok(r) -> bool:
        specific = [c for c in r["governing_sops"] if c["valid"] and not standing(c)]
        return not r["similar"] and (r["no_specific_procedure"] or not specific)

    def sop_hit(r, include_standing: bool, include_linked: bool = True) -> bool:
        linked = {s["chunk_id"] for s in r["sop_sources"] if s.get("linked_by")}
        return any(any(c["doc_id"] == d and section_matches(c["section"] or "", s) for d, s in r["golden"]["sops"])
                   for c in all_citations(r)
                   if (include_standing or not standing(c)) and (include_linked or c.get("chunk_id") not in linked))

    labelled = [r for r in drafted if r["golden"]["category_6m"]]
    classes = sorted({r["golden"]["category_6m"] for r in labelled})
    verified = [ok for r in drafted for ok in
                ([c["supported"] for c in r["summary"]] +
                 ([r["severity_rationale"]["supported"]] if r["severity_rationale"] else []) +
                 [h["grounded"] for h in r["hypotheses"]])]
    recurrent = [r for r in rows if r["truth_recurrent"]]
    with_sops = [r for r in drafted if r["golden"]["sops"]]
    llm = [r["timings"]["llm"] for r in rows if "llm" in r["timings"]]
    sev = SEVERITY_ORDER
    return {
        "similar_case_precision_at_3": round(sum(p_at_3) / len(p_at_3), 3) if p_at_3 else None,
        "novel_case_abstains": ratio(sum(novel_ok(r) for r in novel), len(novel)),
        "novel_with_possible_match": sum(bool(r.get("possible")) for r in novel),
        "recurrence_detected_vs_history": ratio(sum(bool(r["recurrence_prior_ids"]) == r["truth_recurrent"]
                                                    for r in rows), len(rows)),
        "possible_recurrence_flagged": ratio(sum(bool(r["recurrence_prior_ids"] or r.get("possible_recurrence_ids"))
                                                 for r in recurrent), len(recurrent)),
        "recurrence_rule_applied": ratio(sum(sev.get(r["severity_suggested"] or "Minor", 0) >= 1
                                             for r in recurrent), len(recurrent)),
        "category_6m_macro_f1": macro_f1([(r["category_6m"], r["golden"]["category_6m"]) for r in labelled], classes),
        "category_6m_majority_baseline_f1": macro_f1([(majority, r["golden"]["category_6m"]) for r in labelled], classes),
        "category_6m_accuracy": ratio(sum(r["category_6m"] == r["golden"]["category_6m"] for r in labelled), len(labelled)),
        "severity_suggestion_agreement": ratio(sum(r["severity_suggested"] == r["golden"]["severity"] for r in drafted),
                                               len(drafted)),
        "severity_below_label": sum(sev[r["severity_suggested"]] < sev[r["golden"]["severity"]] for r in drafted),
        "unsupported_claim_rate": ratio(sum(not ok for ok in verified), len(verified)),
        "governing_sop_hit": ratio(sum(sop_hit(r, True) for r in with_sops), len(with_sops)),
        "governing_sop_hit_without_standing": ratio(sum(sop_hit(r, False) for r in with_sops), len(with_sops)),
        "governing_sop_hit_search_only": ratio(sum(sop_hit(r, False, False) for r in with_sops), len(with_sops)),
        "capa_retraining_flags": sum(bool(r["capa_flags"]) for r in rows),
        "schema_valid_after_one_retry": ratio(len(drafted), len(rows)),
        "near_context_limit": sum(bool(r.get("llm_stats", {}).get("near_context_limit")) for r in rows),
        "llm_seconds_p50": pct(llm, 0.5),
        "llm_seconds_p95": pct(llm, 0.95),
    }


if __name__ == "__main__":
    main()
