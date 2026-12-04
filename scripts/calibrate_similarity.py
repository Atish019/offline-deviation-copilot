"""Choose the "similar past deviation" threshold on the HISTORY only (development data).

Leave-one-out: each closed deviation is used as a query (its event text only, as a new
case would be written), the rest of the history is searched, and each retrieved case is
labelled similar if it belongs to the same planted pattern or scenario. The new cases
(the test set) are not touched.

Selection rule: the highest-recall threshold whose precision is at least MIN_PRECISION.
Recall comes first because the errors are not symmetric: a missed recurrence understates
severity (SOP-QA-001 6.6), while a false match is shown to the investigator, who can
dismiss it. Note: the history is template-generated, so its scores run higher than for
hand-written cases; the threshold is therefore not pushed to the F1 optimum.

Run:  python -m scripts.calibrate_similarity
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from app import config
from app.deviations import HISTORY_PATH, event_text, history_retriever

OUT = config.PROJECT_ROOT / "eval" / "calibration_similarity.json"
MIN_PRECISION = 0.80


def main() -> None:
    raw = [json.loads(line) for line in HISTORY_PATH.read_text().splitlines() if line.strip()]
    label = {r["id"]: r["_eval"]["pattern"] or r["_eval"]["scenario"] for r in raw}  # scoring only
    retriever = history_retriever(top_k=config.RERANK_POOL)
    queries = [event_text(r) for r in raw]
    cands = retriever.candidates(queries)
    cands = [[h for h in hits if h.chunk.chunk_id != r["id"]] for r, hits in zip(raw, cands)]
    ranked = retriever.rerank(queries, cands)

    pairs = [(h.rerank, label[h.chunk.chunk_id] == label[r["id"]]) for r, hits in zip(raw, ranked) for h in hits]
    total_pos = sum(sum(label[o["id"]] == label[r["id"]] for o in raw if o is not r) for r in raw)
    rows = []
    for t in [round(x * 0.05, 2) for x in range(1, 18)] + [round(0.90 + x * 0.01, 2) for x in range(10)]:
        tp = sum(1 for s, pos in pairs if s >= t and pos)
        fp = sum(1 for s, pos in pairs if s >= t and not pos)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / total_pos if total_pos else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"threshold": t, "precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)})
    eligible = [x for x in rows if x["precision"] >= MIN_PRECISION]
    best = max(eligible, key=lambda x: (x["recall"], x["precision"]))
    result = {
        "method": "leave-one-out over history.jsonl; positives share a planted pattern or scenario",
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "index_version": retriever.index_version,
        "queries": len(raw), "scored_pairs": len(pairs), "positive_pairs_in_history": total_pos,
        "rule": f"max recall subject to precision >= {MIN_PRECISION}", "chosen": best, "grid": rows,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for row in rows:
        mark = "  <- chosen" if row is best else ""
        print(f"  t={row['threshold']:.2f}  P={row['precision']:.3f}  R={row['recall']:.3f}  F1={row['f1']:.3f}{mark}")
    print(f"-> {OUT.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
