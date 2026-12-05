"""Deviation records: the closed history (searchable) and new cases (to investigate).

Fields whose name starts with "_" (the `_eval` scoring labels) are removed on load, so
they can never reach the index, the prompt or the screen.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from app import config
from app.chunking import Chunk

HISTORY_PATH = config.DATA_DIR / "deviations" / "history.jsonl"
NEW_CASES_PATH = config.DATA_DIR / "deviations" / "new_cases.jsonl"
HOLDOUT_CASES_PATH = config.DATA_DIR / "deviations" / "new_cases_holdout.jsonl"
HOLDOUT2_CASES_PATH = config.DATA_DIR / "deviations" / "new_cases_holdout2.jsonl"
CASE_SETS = {"main": NEW_CASES_PATH, "holdout": HOLDOUT_CASES_PATH, "holdout2": HOLDOUT2_CASES_PATH}
HISTORY_COLLECTION = "deviation_history"


def public(record: dict) -> dict:
    return {k: v for k, v in record.items() if not k.startswith("_")}


def _load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [public(json.loads(line)) for line in f if line.strip()]


def load_history() -> list[dict]:
    return _load(HISTORY_PATH)


def load_new_cases(which: str = "main") -> list[dict]:
    """The new (open) cases to investigate: "main", or the later-written "holdout" / "holdout2" sets."""
    return _load(CASE_SETS[which])


def load_all_new_cases() -> list[dict]:
    return [c for which in CASE_SETS for c in load_new_cases(which)]


def event_text(rec: dict) -> str:
    """What was observed: used as the search query for a new case."""
    return (f"{rec['title']}. Area: {rec['area']}. Equipment: {rec['equipment_id']}. "
            f"Product: {rec['product']}. {rec['description']}")


def record_text(rec: dict) -> str:
    """Full text of a record as shown to the model and quoted from."""
    lines = [
        f"{rec['id']}: {rec['title']}",
        f"Date occurred: {rec['date_occurred']}. Area: {rec['area']}. Equipment: {rec['equipment_id']}. "
        f"Product: {rec['product']}. Batch: {rec['batch_no']}.",
        f"Description: {rec['description']}",
        f"Immediate action: {rec['immediate_action']}",
    ]
    if "root_cause" in rec:  # closed history only
        lines += [
            f"Category (6M): {rec['category_6m']}. Severity: {rec['severity']}.",
            f"Root cause: {rec['root_cause']}",
            "CAPA: " + " ".join(f"{c['type'].capitalize()}: {c['action']}" for c in rec.get("capa", [])),
            "Linked SOP: " + ", ".join(f"{s['doc_id']} section {s['section']}" for s in rec.get("linked_sop", [])),
        ]
    return "\n".join(lines)


def as_chunk(rec: dict) -> Chunk:
    """A deviation record in the shape the retriever and citation checker use."""
    return Chunk(
        chunk_id=rec["id"], doc_id=rec["id"], title=rec["title"], doc_type="deviation",
        version="", status=rec.get("status", "New"), effective_date=rec["date_occurred"],
        section="record", heading=rec["title"], text=record_text(rec),
        source_file=str(_source_path(rec).relative_to(config.PROJECT_ROOT)),
    )


def _source_path(rec: dict) -> Path:
    if "root_cause" in rec:
        return HISTORY_PATH
    if rec["id"].startswith("HD-"):
        return HOLDOUT_CASES_PATH
    return HOLDOUT2_CASES_PATH if rec["id"].startswith("H2-") else NEW_CASES_PATH


_LINKED = re.compile(r"([A-Z0-9]+(?:-[A-Z0-9]+)+) section (\d+(?:\.\d+)*)")


def linked_sections(text: str) -> list[tuple[str, str]]:
    """The SOP sections QA linked when it closed a past deviation (its "Linked SOP:" line)."""
    line = next((ln for ln in text.splitlines() if ln.startswith("Linked SOP:")), "")
    return _LINKED.findall(line)


_HEADER = re.compile(r"Area: (?P<area>[^\n]+?)\. Equipment: [^\n]+?\. Product: (?P<product>[^\n]+?)\. Batch:")
_STRENGTH = re.compile(r".+?\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml)\b", re.IGNORECASE)


def record_phrases(text: str) -> list[str]:
    """Names that are fields of a deviation record: area and product (also without the dosage form).

    A claim may repeat them ("in Granulation Suite 2", "Paracetamol 500 mg") without the
    digits counting as measured values; the checker still requires them to be in the record.
    """
    m = _HEADER.search(text)
    if not m:
        return []
    phrases = [m["area"], m["product"]]
    short = _STRENGTH.match(m["product"])
    if short and short[0] != m["product"]:
        phrases.append(short[0])
    return phrases


SIMILAR_INSTRUCTION = (
    "Given a new pharmaceutical manufacturing deviation, retrieve past deviations "
    "with the same failure mode on the same kind of equipment or process step"
)


def history_retriever(*, use_bm25: bool = True, use_reranker: bool = True, top_k: int | None = None):
    from app.retrieve import Retriever

    return Retriever(
        use_bm25=use_bm25, use_reranker=use_reranker, collection=HISTORY_COLLECTION,
        chunks=[as_chunk(r) for r in load_history()], effective_only=False,
        query_instruction=SIMILAR_INSTRUCTION, top_k=top_k or config.SIMILAR_TOP_K,
    )


def governing_retriever(**kwargs):
    """Search for the requirement a deviation broke: effective SOP and regulation sections
    that set requirements (purpose, scope, references and revision history left out)."""
    from app import index
    from app.retrieve import Retriever

    return Retriever(chunks=[c for c in index.load_chunks() if c.sets_requirements], **kwargs)


def days_between(earlier: str, later: str) -> int:
    return (date.fromisoformat(later) - date.fromisoformat(earlier)).days
