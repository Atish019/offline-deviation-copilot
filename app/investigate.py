"""Draft an investigation for one deviation from the terminal.

    python -m app.investigate NEW-001
    python -m app.investigate --replay DEV-2026-083   # development: a closed case replayed as new
    python -m app.investigate NEW-001 --json
"""

from __future__ import annotations

import argparse

from app import config
from app.audit import AuditLog
from app.copilot import investigate, to_json, to_markdown
from app.deviations import governing_retriever, history_retriever, load_history, load_new_cases

OUTCOME_FIELDS = ("closure_date", "status", "category_6m", "root_cause", "severity", "capa", "linked_sop",
                  "recurrence_of")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("case_id", nargs="?")
    p.add_argument("--replay", help="a history id, replayed as a new case without its outcome (development only)")
    p.add_argument("--model", default=config.LLM_MODEL)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()

    if args.replay:
        rec = next(r for r in load_history() if r["id"] == args.replay)
        case = {k: v for k, v in rec.items() if k not in OUTCOME_FIELDS}
    else:
        case = next(c for c in load_new_cases() + load_new_cases(holdout=True) if c["id"] == args.case_id)

    r = investigate(case, governing_retriever(), history_retriever(), AuditLog(config.AUDIT_DB), model=args.model)
    if args.json:
        print(to_json(r))
        return
    print(to_markdown(r))
    print("\n--- verification")
    for c in r.summary:
        print(f"  summary  [{'OK' if c.supported else 'DROPPED: ' + c.reason}] {c.statement[:90]}")
    for h in r.hypotheses:
        print(f"  hypothesis [{'grounded' if h.grounded else h.reason}] {h.hypothesis[:90]}")
    print(f"  similar: {[(h.chunk.doc_id, round(h.rerank, 3)) for h in r.context.similar]}")
    print(f"  recurrence (12 months): {r.context.prior_in_window}   severity model={r.severity_model} "
          f"suggested={r.severity_suggested}")
    print(f"  status={r.status} attempts={r.attempts} timings={ {k: round(v, 1) for k, v in r.timings.items()} }")
    print(f"  audit entry #{r.audit['seq']}  hash {r.audit['hash'][:16]}...")


if __name__ == "__main__":
    main()
