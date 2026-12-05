"""Choose the "similar past deviation" threshold on DEVELOPMENT data only.

Two query sets, both scored against the closed history:
- rewrites (data/deviations/calibration_rewrites.jsonl): one history record per recurring
  label, rewritten by hand in free shop-floor wording. The record it was rewritten from is
  removed from the search, so a match must be another record of the same pattern. This is
  the set the threshold is chosen on: new deviations are written by people, not by the
  history's template.
- history leave-one-out: each closed deviation's event text against the rest. Reported for
  comparison. The history is template-generated, so here true matches score near 1.0;
  a threshold chosen on it alone (0.90 in v1) missed hand-written recurrences.
The new cases and the holdout cases (the test sets) are not touched.

Selection rule (unchanged from v1): the highest-recall threshold whose precision is at least
MIN_PRECISION. A second, lower "possible match" threshold (Change 5) is the highest one that keeps
recall >= POSSIBLE_RECALL on the rewrites; possible matches are shown only when no case reaches
the first threshold, and never raise severity in code. Recall comes first because a missed recurrence understates severity
(SOP-QA-001 6.6), while a false match is shown to the investigator, who can dismiss it.

Run:  python -m scripts.calibrate_similarity
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from app import config
from app.deviations import HISTORY_PATH, event_text, history_retriever

OUT = config.PROJECT_ROOT / "eval" / "calibration_similarity.json"
REWRITES = config.DATA_DIR / "deviations" / "calibration_rewrites.jsonl"
MIN_PRECISION = 0.80
POSSIBLE_RECALL = 0.90
GRID = [round(x * 0.05, 2) for x in range(1, 18)] + [round(0.90 + x * 0.01, 2) for x in range(10)]


def grid(pairs: list[tuple[float, bool]], total_pos: int) -> list[dict]:
    rows = []
    for t in GRID:
        tp = sum(1 for s, pos in pairs if s >= t and pos)
        fp = sum(1 for s, pos in pairs if s >= t and not pos)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / total_pos if total_pos else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"threshold": t, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)})
    return rows


def score(retriever, queries: list[str], query_labels: list[str], exclude: list[str], label: dict, ids: list[str]):
    cands = retriever.candidates(queries)
    cands = [[h for h in hits if h.chunk.chunk_id != ex] for ex, hits in zip(exclude, cands)]
    ranked = retriever.rerank(queries, cands)
    pairs = [(h.rerank, label[h.chunk.chunk_id] == ql) for ql, hits in zip(query_labels, ranked) for h in hits]
    total_pos = sum(sum(label[i] == ql and i != ex for i in ids) for ql, ex in zip(query_labels, exclude))
    return pairs, total_pos


def main() -> None:
    raw = [json.loads(line) for line in HISTORY_PATH.read_text().splitlines() if line.strip()]
    label = {r["id"]: r["_eval"]["pattern"] or r["_eval"]["scenario"] for r in raw}  # scoring only
    ids = list(label)
    rewrites = [json.loads(line) for line in REWRITES.read_text().splitlines() if line.strip()]
    retriever = history_retriever(top_k=config.RERANK_POOL)

    rw_pairs, rw_pos = score(retriever, [event_text(r) for r in rewrites], [label[r["rewrite_of"]] for r in rewrites],
                             [r["rewrite_of"] for r in rewrites], label, ids)
    loo_pairs, loo_pos = score(retriever, [event_text(r) for r in raw], [label[r["id"]] for r in raw],
                               [r["id"] for r in raw], label, ids)
    rw_rows, loo_rows = grid(rw_pairs, rw_pos), grid(loo_pairs, loo_pos)
    eligible = [x for x in rw_rows if x["precision"] >= MIN_PRECISION]
    best = max(eligible, key=lambda x: (x["recall"], x["precision"]))
    at_best_loo = next(x for x in loo_rows if x["threshold"] == best["threshold"])
    possible = max((x for x in rw_rows if x["recall"] >= POSSIBLE_RECALL and x["threshold"] < best["threshold"]),
                   key=lambda x: x["threshold"])
    result = {
        "method": "threshold chosen on hand-written rewrites of history records (source record excluded); "
                  "history leave-one-out reported for comparison",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index_version": retriever.index_version,
        "rule": f"max recall subject to precision >= {MIN_PRECISION}, on the rewrites",
        "chosen": best, "history_loo_at_chosen": at_best_loo,
        "possible_rule": f"highest threshold below the chosen one with recall >= {POSSIBLE_RECALL}, on the rewrites",
        "possible": possible,
        "rewrites": {"queries": len(rewrites), "scored_pairs": len(rw_pairs), "positive_pairs": rw_pos, "grid": rw_rows},
        "history_loo": {"queries": len(raw), "scored_pairs": len(loo_pairs), "positive_pairs": loo_pos, "grid": loo_rows},
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("  t      rewrites P / R       history-LOO P / R")
    for a, b in zip(rw_rows, loo_rows):
        mark = "  <- chosen" if a is best else ("  <- possible" if a is possible else "")
        print(f"  {a['threshold']:.2f}   {a['precision']:.3f} / {a['recall']:.3f}      {b['precision']:.3f} / {b['recall']:.3f}{mark}")
    print(f"-> {OUT.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
