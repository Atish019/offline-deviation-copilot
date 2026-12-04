"""Ask one question from the terminal.

    python -m app.ask "What is the maximum hold time of the lubricated blend?"
    python -m app.ask --model qwen3.5:4b "..."
    python -m app.ask --verify-audit
"""

from __future__ import annotations

import argparse

from app import config
from app.audit import AuditLog
from app.qa import answer_question
from app.retrieve import Retriever


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?")
    p.add_argument("--model", default=config.LLM_MODEL)
    p.add_argument("--no-reranker", action="store_true")
    p.add_argument("--no-bm25", action="store_true")
    p.add_argument("--verify-audit", action="store_true")
    args = p.parse_args()

    log = AuditLog(config.AUDIT_DB)
    if args.verify_audit:
        ok, bad = log.verify()
        print(f"audit chain intact: {ok}" + ("" if ok else f" (first broken entry: {bad})"))
        print(f"head hash: {log.head()}")
        return
    if not args.question:
        p.error("give a question")

    retriever = Retriever(use_bm25=not args.no_bm25, use_reranker=not args.no_reranker)
    r = answer_question(args.question, retriever, log, model=args.model)

    print(f"\n{r.answer}\n")
    for cl in r.claims:
        verdict = "SUPPORTED" if cl.supported else f"DROPPED ({cl.reason})"
        score = "" if cl.support_score is None else f", support {cl.support_score:.2f}"
        print(f"  claim [{verdict}{score}]: {cl.statement}")
        for c in cl.citations:
            mark = "quote OK" if c.valid else "quote REJECTED"
            moved = f" (model cited {c.source}, found here)" if c.reattributed else ""
            print(f"      [{mark}] {c.label or c.source}{moved}: \"{c.quote}\"")
    print(f"\nstatus: {r.status}")
    print("retrieved:", ", ".join(f"{h.chunk.label} ({h.rerank:.3f})" if h.rerank is not None
                                   else h.chunk.label for h in r.hits))
    print("timings (s):", {k: round(v, 1) for k, v in r.timings.items()})
    print(f"audit entry #{r.audit['seq']}  hash {r.audit['hash'][:16]}...")


if __name__ == "__main__":
    main()
