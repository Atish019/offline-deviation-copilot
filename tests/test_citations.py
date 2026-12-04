from app.chunking import Chunk
from app.qa import (ABSTAIN_TEXT, SCHEMA, Citation, QAOutput, check_citations, decide, evidence_ok,
                    normalise, schema_for)
from app.retrieve import Hit, rrf_fuse


def make_hit(text: str, section: str = "6.4", rerank: float | None = 0.9) -> Hit:
    chunk = Chunk(
        chunk_id=f"SOP-X#{section}", doc_id="SOP-X", title="Test SOP", doc_type="SOP",
        version="3", status="Effective", effective_date="2026-01-01", section=section,
        heading=f"{section} Hold time", text=text, source_file="x.md",
    )
    return Hit(chunk=chunk, rerank=rerank)


HITS = [make_hit("6.4 Hold time\n\n6.4.1 The lubricated blend shall be compressed within 48 hours of the end of lubrication.")]


def test_verbatim_quote_is_accepted_despite_case_and_spacing():
    out = QAOutput(answerable=True, answer="48 hours per SOP-X 6.4",
                   citations=[Citation(source="[S1]", quote="The  lubricated blend shall be COMPRESSED within 48 hours")])
    [c] = check_citations(out, HITS)
    assert c.valid and c.doc_id == "SOP-X" and c.section == "6.4"
    assert decide(out, [c]) == ("answered", "48 hours per SOP-X 6.4")


def test_paraphrased_quote_is_rejected_and_answer_withheld():
    out = QAOutput(answerable=True, answer="72 hours",
                   citations=[Citation(source="S1", quote="blend may be held for 72 hours")])
    checked = check_citations(out, HITS)
    assert not checked[0].quote_ok
    assert decide(out, checked) == ("abstained_unverified", ABSTAIN_TEXT)


def test_source_that_was_not_retrieved_is_rejected():
    out = QAOutput(answerable=True, answer="x",
                   citations=[Citation(source="S4", quote="The lubricated blend shall be compressed")])
    [c] = check_citations(out, HITS)
    assert not c.source_ok and not c.valid


def test_too_short_quote_proves_nothing():
    out = QAOutput(answerable=True, answer="48", citations=[Citation(source="S1", quote="48")])
    assert not check_citations(out, HITS)[0].valid


def test_model_abstention_is_kept():
    out = QAOutput(answerable=False, answer="Not covered.", citations=[])
    assert decide(out, []) == ("abstained_model", ABSTAIN_TEXT)


def test_evidence_gate():
    assert not evidence_ok([], use_reranker=True)
    assert not evidence_ok([make_hit("t", rerank=0.01)], use_reranker=True)
    assert evidence_ok([make_hit("t", rerank=0.5)], use_reranker=True)
    assert evidence_ok([make_hit("t", rerank=None)], use_reranker=False)


def test_schema_only_allows_shown_source_ids():
    s = schema_for(3)
    assert s["$defs"]["Citation"]["properties"]["source"]["enum"] == ["S1", "S2", "S3"]
    assert "enum" not in SCHEMA["$defs"]["Citation"]["properties"]["source"]  # base untouched


def test_normalise_unifies_dashes_and_markup():
    assert normalise("**1.5–2.5% w/w**.") == normalise("1.5-2.5% w/w")


def test_rrf_rewards_agreement():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]
