"""Does the governing-SOP search find the section a deviation broke? Checked on the HISTORY only.

Each closed deviation's event text is the query (as a new case would be written); its
`linked_sop` sections, recorded by QA at closure, are the gold. Compared: searching all
effective sections (as in Phase 3 v1) vs. only sections that set requirements
(app.deviations.governing_retriever). Development data only; the new cases are not used.

Run:  python -m scripts.check_governing_retrieval
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

from app import config
from app.chunking import section_matches
from app.deviations import event_text, governing_retriever, load_history
from app.retrieve import Retriever

OUT = config.PROJECT_ROOT / "eval" / "governing_retrieval_history.json"


def score(history: list[dict], ranked: list[list]) -> dict:
    hit = recall = framing = 0.0
    for rec, hits in zip(history, ranked):
        gold = [(s["doc_id"], s["section"]) for s in rec["linked_sop"]]
        found = [g for g in gold if any(h.chunk.doc_id == g[0] and section_matches(h.chunk.section, g[1]) for h in hits)]
        hit += bool(found)
        recall += len(found) / len(gold)
        framing += sum(not h.chunk.sets_requirements for h in hits) / max(1, len(hits))
    n = len(history)
    return {"gold_hit_at_k": round(hit / n, 3), "gold_section_recall_at_k": round(recall / n, 3),
            "share_of_framing_sections_in_top_k": round(framing / n, 3)}


def main() -> None:
    history = [h for h in load_history() if h.get("linked_sop")]
    queries = [event_text(h) for h in history]
    result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "queries": len(history),
              "top_k": config.TOP_K}
    for name, retriever in (("all_sections", Retriever()), ("requirement_sections", governing_retriever())):
        ranked = retriever.rerank(queries, retriever.candidates(queries))
        ranked = [[h for h in hits if (h.rerank or 0) >= config.EVIDENCE_MIN_RERANK] for hits in ranked]
        result[name] = score(history, ranked)
        print(f"  {name:22} {result[name]}")
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"-> {OUT.relative_to(config.PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
