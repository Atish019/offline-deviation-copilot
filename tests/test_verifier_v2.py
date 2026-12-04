"""Change 4 of eval/CHANGELOG.md: quote normalisation, dates and record fields, and the
co-pilot's governing-SOP logic. Every relaxation has a test showing the wrong fact is still caught."""

from app.chunking import Chunk
from app.copilot import Context, DeviationDraft, assemble, software_check_text
from app.deviations import as_chunk, record_phrases, record_text
from app.qa import claim_dates, claim_numbers, find_dates, numbers_supported, quote_in
from app.retrieve import Hit

CASE = {"id": "NEW-900", "date_occurred": "2026-11-10", "area": "Granulation Suite 2", "equipment_id": "RMG-02",
        "product_code": "PCM-500", "product": "Paracetamol 500 mg tablets", "batch_no": "PCM-500-26802",
        "title": "Metal fragment in wet mass",
        "description": "At 10:40 a 3 mm metal fragment was found on the sieve. The suspension was prepared at 06:00 on 9 Nov.",
        "immediate_action": "Batch ON HOLD."}
C0_TEXT = record_text(CASE)


# --- quote normalisation ---

def test_quotation_marks_inside_a_quote_do_not_count():
    src = 'An instrument whose calibration is overdue is labelled "OUT OF CALIBRATION" and removed from use.'
    assert quote_in("An instrument whose calibration is overdue is labelled OUT OF CALIBRATION and removed", src)
    assert quote_in('"Retraining" alone is not acceptable', "Retraining alone is not acceptable.")
    assert quote_in("the operator's signature", "It carried only the operator's signature.")  # apostrophe kept


def test_table_separator_row_does_not_count():
    src = "6.3.2 Audit trail review frequency:\n\n| System | Review |\n|---|---|\n| CDS | Before release |"
    assert quote_in("Audit trail review frequency: | System | Review | | CDS | Before release |", src)
    assert not quote_in("Audit trail review frequency: | System | Monthly |", src)


# --- dates ---

def test_dates_in_common_formats_are_found():
    found, rest = find_dates("On 2026-11-10, then 23 Nov 2026, November 5, 2026, 25 Nov and July 2026.")
    assert set(found) == {(2026, 11, 10), (2026, 11, 23), (2026, 11, 5), (None, 11, 25), (2026, 7, None)}
    assert not any(ch.isdigit() for ch in rest)


def test_words_that_look_like_months_are_not_dates():
    assert claim_dates("The label was marked 12 times and may be reused.") == []


def test_a_date_from_the_record_header_is_supported_without_being_in_the_quote():
    quote = "At 10:40 a 3 mm metal fragment was found on the sieve."
    assert numbers_supported("On 2026-11-10 at 10:40 a 3 mm fragment was found.", [quote], [C0_TEXT])
    assert numbers_supported("On 10 November 2026 a 3 mm fragment was found.", [quote], [C0_TEXT])


def test_a_wrong_date_is_still_caught():
    quote = "At 10:40 a 3 mm metal fragment was found on the sieve."
    assert not numbers_supported("On 2026-11-12 a 3 mm fragment was found.", [quote], [C0_TEXT])
    assert not numbers_supported("On 10 Dec 2026 a 3 mm fragment was found.", [quote], [C0_TEXT])


def test_a_date_without_year_in_the_record_takes_the_record_year():
    quote = "The suspension was prepared at 06:00 on 9 Nov."
    assert numbers_supported("The suspension was prepared at 06:00 on 9 Nov 2026.", [quote], [C0_TEXT])
    assert not numbers_supported("The suspension was prepared at 06:00 on 9 Nov 2025.", [quote], [C0_TEXT])


# --- record fields ---

def test_record_phrases_are_area_and_product():
    assert record_phrases(C0_TEXT) == ["Granulation Suite 2", "Paracetamol 500 mg tablets", "Paracetamol 500 mg"]


def test_area_and_product_digits_are_not_measured_values():
    quote = "At 10:40 a 3 mm metal fragment was found on the sieve."
    claim = "A 3 mm fragment was found in Granulation Suite 2 during Paracetamol 500 mg production."
    assert claim_numbers(claim, record_phrases(C0_TEXT)) == ["3"]
    assert numbers_supported(claim, [quote], [C0_TEXT], record_phrases(C0_TEXT))


def test_a_wrong_area_or_value_is_still_caught():
    quote = "At 10:40 a 3 mm metal fragment was found on the sieve."
    phrases = record_phrases(C0_TEXT)
    assert not numbers_supported("A 3 mm fragment was found in Granulation Suite 4.", [quote], [C0_TEXT], phrases)
    assert not numbers_supported("A 5 mm fragment was found in Granulation Suite 2.", [quote], [C0_TEXT], phrases)


# --- governing-SOP logic of the co-pilot ---

def _hit(doc, section, text, doc_type="SOP", standing=False, heading=None):
    c = Chunk(chunk_id=f"{doc}#{section}", doc_id=doc, title="t", doc_type=doc_type, version="1",
              status="Effective", effective_date="2026-01-01", section=section,
              heading=heading or f"{section} Heading", text=text, source_file="x")
    return Hit(chunk=c, rerank=0.9, extra={"standing": True} if standing else {})


def _draft(**overrides):
    base = {
        "summary": [{"statement": "On 2026-11-10 a 3 mm fragment was found in Granulation Suite 2.",
                     "citations": [{"source": "C0", "quote": "At 10:40 a 3 mm metal fragment was found on the sieve."}]}],
        "hypotheses": [{"category_6m": "Machine", "hypothesis": "A chipped blade of RMG-02 shed the 3 mm fragment.",
                        "why_chain": ["fragment found"], "confidence": "medium",
                        "evidence": [{"source": "S1", "quote": "Blades are inspected before each batch."}]}],
        "most_likely_category_6m": "Machine",
        "capa_ideas": [],
        "severity_suggestion": "Major",
        "severity_rationale": {"statement": "The event has a potential impact on product quality.",
                               "citations": [{"source": "S2", "quote": "Major: potential impact on product quality."}]},
        "governing_sop_citations": [{"source": "S3", "quote": "Labelling materials issued for a batch shall be examined."}],
        "no_specific_procedure": False,
    }
    base.update(overrides)
    return DeviationDraft.model_validate(base)


def _context(similar=()):
    sops = [_hit("SOP-PRD-011", "6.2", "Blades are inspected before each batch."),
            _hit("SOP-QA-001", "6.3", "Major: potential impact on product quality.", standing=True),
            _hit("21-CFR-211", "211.125", "Labelling materials issued for a batch shall be examined.", doc_type="regulation")]
    return Context(CASE, sops, list(similar), [], None)


def test_hypothesis_may_restate_case_facts_without_citing_c0():
    r = assemble(_context(), _draft(), {"summary:0": 0.9, "rationale": 0.9})
    assert r.summary[0].supported  # date and area from the record header
    assert r.hypotheses[0].grounded  # RMG-02 and 3 mm come from C0, the case under review


def test_hypothesis_value_from_nowhere_is_still_caught():
    d = _draft(hypotheses=[{"category_6m": "Machine", "hypothesis": "The blade was 7 mm short.", "why_chain": [],
                            "confidence": "low", "evidence": [{"source": "S1", "quote": "Blades are inspected before each batch."}]}])
    assert not assemble(_context(), d, {}).hypotheses[0].grounded


def test_regulations_are_reported_apart_and_no_specific_procedure_is_decided_in_code():
    r = assemble(_context(), _draft(), {"summary:0": 0.9, "rationale": 0.9})
    assert r.governing_sops == []
    assert [c.doc_id for c in r.applicable_regulations] == ["21-CFR-211"]
    assert r.no_specific_procedure is True and r.no_specific_procedure_model is False


def test_a_verified_plant_sop_citation_means_a_specific_procedure_exists():
    d = _draft(governing_sop_citations=[{"source": "S1", "quote": "Blades are inspected before each batch."}],
               no_specific_procedure=True)
    r = assemble(_context(), d, {})
    assert [c.doc_id for c in r.governing_sops] == ["SOP-PRD-011"] and r.no_specific_procedure is False


def test_standing_sections_alone_do_not_count_as_a_specific_procedure():
    d = _draft(governing_sop_citations=[{"source": "S2", "quote": "Major: potential impact on product quality."}])
    assert assemble(_context(), d, {}).no_specific_procedure is True


def test_the_software_check_is_a_citable_source():
    ctx = _context()
    src = ctx.sources()
    assert "R0" in src and "No similar deviation within the previous 12 months." in src["R0"].chunk.text
    d = _draft(summary=[{"statement": "No similar deviation was found in the previous 12 months.",
                         "citations": [{"source": "R0", "quote": "No similar deviation within the previous 12 months."}]}])
    assert assemble(ctx, d, {"summary:0": 0.9}).summary[0].supported


def test_precedent_note_when_qa_classified_a_similar_case_higher():
    past = {**CASE, "id": "DEV-2025-031", "date_occurred": "2025-08-25", "category_6m": "Machine",
            "root_cause": "x", "severity": "Critical", "capa": [], "linked_sop": []}
    similar = Hit(chunk=as_chunk(past), rerank=0.95)
    ctx = _context([similar])
    assert "classified Critical" in software_check_text(ctx)
    r = assemble(ctx, _draft(), {})
    assert r.severity_suggested == "Major" and "DEV-2025-031 as Critical" in r.severity_precedent_note


def test_framing_sections_do_not_set_requirements():
    assert not _hit("SOP-X", "2", "x", heading="2. Scope").chunk.sets_requirements
    assert not _hit("SOP-X", "8", "x", heading="8. Revision history").chunk.sets_requirements
    assert not _hit("21-CFR-11", "11.1", "x", heading="§ 11.1 Scope.").chunk.sets_requirements
    assert _hit("SOP-X", "6.2", "x", heading="6.2 Calibration status").chunk.sets_requirements
    assert _hit("SOP-X", "3", "x", heading="3. Responsibilities").chunk.sets_requirements
