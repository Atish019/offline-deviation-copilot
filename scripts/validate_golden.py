"""Sanity-check the golden sets against the corpus before any model is evaluated.

- Every answerable SOP question: the gold section exists in an effective document and
  contains each required fact (so the test is fair).
- Version traps: the forbidden value really is in the superseded / older text.
- Golden deviations: every referenced SOP section exists.

Run:  python -m scripts.validate_golden
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOC_DIRS = [ROOT / "data" / "sops", ROOT / "data" / "regulations"]


def parse(path: Path) -> tuple[dict, dict[str, str]]:
    text = path.read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        head, text = text[3:].split("---", 1)
        for line in head.strip().splitlines():
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()
    sections: dict[str, list[str]] = {}
    current = None
    for line in text.splitlines():
        m = re.match(r"^#{2,4}\s+(?:§\s*)?(\d+(?:\.\d+)*)\.?\s", line)
        if m:
            current = m.group(1)
            sections.setdefault(current, [])
        if current:
            sections[current].append(line)
    return meta, {k: "\n".join(v) for k, v in sections.items()}


def section_text(sections: dict[str, str], sec: str) -> str:
    return "\n".join(t for k, t in sections.items() if k == sec or k.startswith(sec + "."))


docs = {}
for d in DOC_DIRS:
    for p in sorted(d.glob("*.md")):
        meta, secs = parse(p)
        docs.setdefault(meta["doc_id"], []).append((meta, secs))


def effective(doc_id: str):
    for meta, secs in docs.get(doc_id, []):
        if meta.get("status") == "Effective":
            return secs
    return None


problems = []

QA_SETS = [ROOT / "eval" / "golden_sop_qa.jsonl", ROOT / "eval" / "golden_sop_qa_holdout.jsonl"]
for line in (ln for p in QA_SETS if p.exists() for ln in p.read_text().splitlines() if ln.strip()):
    q = json.loads(line)
    if not q["answerable"]:
        continue
    texts = []
    for doc_id, sec in q["gold"]:
        secs = effective(doc_id)
        if secs is None:
            problems.append(f"{q['id']}: no effective doc {doc_id}")
            continue
        t = section_text(secs, sec)
        if not t:
            problems.append(f"{q['id']}: section {doc_id} {sec} not found")
        texts.append(t)
    blob = "\n".join(texts).lower()
    for alt in q.get("must_include", []):
        if not any(a.lower() in blob for a in alt.split("|")):
            problems.append(f"{q['id']}: '{alt}' not in gold section text")
    for bad in q.get("must_not_include", []):
        if bad.lower() in blob:
            problems.append(f"{q['id']}: forbidden '{bad}' appears in the effective gold section")

history_labels = {(h["_eval"]["pattern"] or h["_eval"]["scenario"])
                  for h in map(json.loads, (ROOT / "data" / "deviations" / "history.jsonl").read_text().splitlines())}
DEV_SETS = [("golden_deviations.jsonl", "new_cases.jsonl"), ("golden_deviations_holdout.jsonl", "new_cases_holdout.jsonl"),
            ("golden_deviations_holdout2.jsonl", "new_cases_holdout2.jsonl")]
for golden_name, cases_name in DEV_SETS:
    case_ids = {json.loads(ln)["id"] for ln in (ROOT / "data" / "deviations" / cases_name).read_text().splitlines() if ln.strip()}
    for line in (ROOT / "eval" / golden_name).read_text().splitlines():
        g = json.loads(line)
        if g["id"] not in case_ids:
            problems.append(f"{g['id']}: no record in {cases_name}")
        if g["expected_similar"] and g["expected_similar"] not in history_labels:
            problems.append(f"{g['id']}: expected_similar {g['expected_similar']} is not a history label")
        if not g["expected_similar"] and g["sops"]:
            problems.append(f"{g['id']}: a novel case must not list governing SOP sections")
        for doc_id, sec in g["sops"]:
            secs = effective(doc_id)
            if secs is None or not section_text(secs, sec):
                problems.append(f"{g['id']}: SOP section {doc_id} {sec} not found")

print(f"documents: {sum(len(v) for v in docs.values())} files, {len(docs)} doc ids")
print("superseded:", [(k, m['version']) for k, v in docs.items() for m, _ in v if m.get("status") != "Effective"])
print("PROBLEMS:" if problems else "All golden items are grounded in the effective corpus.")
for p in problems:
    print("  -", p)
sys.exit(1 if problems else 0)
