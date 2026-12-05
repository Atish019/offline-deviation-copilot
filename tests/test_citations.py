from app.chunking import Chunk
from app.qa import (ABSTAIN_TEXT, source_map, SCHEMA, Citation, Claim, QAOutput, assemble, check_citation,
                    claim_numbers, evidence_ok, normalise, numbers_supported, quote_in, schema_for,
                    support_text)
from app.retrieve import Hit, rrf_fuse


def make_hit(text: str, section: str = "6.4", rerank: float | None = 0.9, doc: str = "SOP-X",
             heading: str | None = None) -> Hit:
    chunk = Chunk(
        chunk_id=f"{doc}#{section}", doc_id=doc, title="Test SOP", doc_type="SOP",
        version="3", status="Effective", effective_date="2026-01-01", section=section,
        heading=heading or f"{section} Heading", text=text, source_file="x.md",
    )
    return Hit(chunk=chunk, rerank=rerank)


HOLD = make_hit("6.4 Hold time\n\n6.4.1 The lubricated blend shall be compressed within 48 hours "
                "of the end of lubrication.")
CAPA = make_hit("6.5 Effectiveness check\n\n6.5.2 For CAPAs from Major deviations, the effectiveness check "
                "is performed 3 months after implementation.", section="6.5", doc="SOP-Y")
TABLE = make_hit("8. Revision history\n\n| Version | Effective | Change |\n|---|---|---|\n"
                 "| 2 | 2025-06-15 | Daily balance verification changed from one point to three points |",
                 section="8", heading="8. Revision history")
HITS = [HOLD, CAPA, TABLE]
SOURCES = source_map(HITS)


def claim(statement, *cits):
    return Claim(statement=statement, citations=[Citation(source=s, quote=q) for s, q in cits])


# --- quote verification ---

def test_verbatim_quote_is_accepted_despite_case_and_spacing():
    c = check_citation(Citation(source="S1", quote="The  lubricated blend shall be COMPRESSED within 48 hours"), SOURCES)
    assert c.valid and not c.reattributed and c.doc_id == "SOP-X" and c.section == "6.4"


def test_paraphrased_quote_is_rejected():
    c = check_citation(Citation(source="S1", quote="blend may be held for 72 hours"), SOURCES)
    assert c.source_ok and not c.quote_ok


def test_wrong_source_id_is_reattributed_when_quote_is_unambiguous():
    c = check_citation(Citation(source="S1", quote="the effectiveness check is performed 3 months after implementation"), SOURCES)
    assert c.valid and c.reattributed and c.doc_id == "SOP-Y"


def test_quote_with_ellipsis_must_match_every_fragment_in_order():
    assert quote_in("The lubricated blend ... within 48 hours", HOLD.chunk.text)
    assert not quote_in("within 48 hours ... The lubricated blend", HOLD.chunk.text)
    assert not quote_in("The lubricated blend ... 48", HOLD.chunk.text)  # fragment too short


def test_section_number_prefixed_by_the_model_is_ignored():
    closure = "6.9 Closure\n\nQA closes the deviation after verifying that the investigation is complete."
    assert quote_in("6.9 QA closes the deviation after verifying that the investigation is complete.", closure)
    assert not quote_in("6.9 QA approves the deviation after verifying", closure)  # rest must still match


def test_table_pipes_do_not_count():
    assert quote_in("2 | 2025-06-15 | Daily balance verification changed from one point to three points", TABLE.chunk.text)


def test_too_short_quote_proves_nothing():
    assert not check_citation(Citation(source="S1", quote="48"), SOURCES).valid


def test_normalise_unifies_dashes_and_markup():
    assert normalise("**1.5–2.5% w/w**.") == normalise("1.5-2.5% w/w")


# --- claim support ---

def test_document_references_are_not_treated_as_facts():
    assert claim_numbers("Per SOP-QA-001 v4 section 6.3, QA confirms within two (2) business days.") == ["2"]
    assert claim_numbers("21 CFR 211.192 and Annex 11 section 9 require a review within 30 days") == ["30"]
    assert claim_numbers("Per 21 CFR Part 11 § 11.10(e), audit trails are required.") == []


def test_numbers_must_appear_in_the_quotes():
    quotes = ["The lubricated blend shall be compressed within 48 hours of the end of lubrication."]
    assert numbers_supported("Per SOP-PRD-011 section 6.4, the hold time is 48 hours.", quotes)
    assert not numbers_supported("Per SOP-PRD-011 section 6.4, the hold time is 72 hours.", quotes)
    assert not numbers_supported("The hold time is 4 hours.", quotes)  # '4' is not '48'


def test_support_text_strips_references():
    assert support_text("Per SOP-QA-001 section 6.3, QA confirms it.") == "QA confirms it"
    assert support_text("According to 21 CFR 211.100, deviations are recorded.") == "deviations are recorded"


def test_assemble_keeps_only_supported_claims():
    out = QAOutput(answerable=True, claims=[
        claim("Per SOP-X section 6.4, the blend is compressed within 48 hours.",
              ("S1", "The lubricated blend shall be compressed within 48 hours")),
        claim("Per SOP-X section 6.4, the blend may be held for 72 hours.",
              ("S1", "The lubricated blend shall be compressed within 48 hours")),
        claim("Software cannot close deviations.", ("S2", "the effectiveness check is performed 3 months")),
    ])
    status, answer, claims = assemble("What is the hold time?", out, HITS, support_scores={0: 0.9, 1: 0.9, 2: 0.02})
    assert status == "answered"
    assert answer == "Per SOP-X section 6.4, the blend is compressed within 48 hours."
    assert [c.supported for c in claims] == [True, False, False]
    assert "number" in claims[1].reason and "support" in claims[2].reason


def test_assemble_abstains_when_nothing_is_verified():
    out = QAOutput(answerable=True, claims=[claim("72 hours", ("S1", "blend may be held for 72 hours"))])
    assert assemble("What is the hold time?", out, HITS, support_scores={})[:2] == ("abstained_unverified", ABSTAIN_TEXT)


def test_history_claims_are_dropped_unless_history_is_asked():
    out = QAOutput(answerable=True, claims=[
        claim("Daily verification changed from one point to three points.",
              ("S3", "Daily balance verification changed from one point to three points"))])
    status, _, claims = assemble("How many points are used for the daily balance check?", out, HITS, {0: 0.9})
    assert status == "abstained_unverified" and "revision history" in claims[0].reason
    status, _, _ = assemble("When did the daily balance check change?", out, HITS, {0: 0.9})
    assert status == "answered"


def test_model_abstention_is_kept():
    out = QAOutput(answerable=False, claims=[])
    assert assemble("What is the hold time?", out, HITS, support_scores=None)[:2] == ("abstained_model", ABSTAIN_TEXT)


# --- gate, schema, fusion ---

def test_evidence_gate():
    assert not evidence_ok([], use_reranker=True)
    assert not evidence_ok([make_hit("t", rerank=0.01)], use_reranker=True)
    assert evidence_ok([make_hit("t", rerank=0.5)], use_reranker=True)
    assert evidence_ok([make_hit("t", rerank=None)], use_reranker=False)


def test_schema_only_allows_shown_source_ids():
    s = schema_for(3)
    assert s["$defs"]["Citation"]["properties"]["source"]["enum"] == ["S1", "S2", "S3"]
    assert "enum" not in SCHEMA["$defs"]["Citation"]["properties"]["source"]  # base untouched


def test_rrf_rewards_agreement():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "a", "d"]]))
    assert fused["a"] == fused["b"] > fused["c"] == fused["d"]


def test_identifiers_must_be_in_the_cited_record_values_in_the_quote():
    record = "Batch: MET-500-26496. Description: RH reached 53% at 06:15 on DH-02."
    quote = ["RH reached 53% at 06:15"]
    # Change 5: a time of day is checked against the cited record, like a date (test_verifier_v3).
    assert claim_numbers("During batch MET-500-26496, RH reached 53% at 06:15.") == ["53"]
    assert numbers_supported("During batch MET-500-26496, RH reached 53% at 06:15.", quote, [record])
    assert not numbers_supported("During batch MET-500-26999, RH reached 53% at 06:15.", quote, [record])
    assert not numbers_supported("During batch MET-500-26496, RH reached 58% at 06:15.", quote, [record])
