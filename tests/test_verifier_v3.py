"""Change 5 of eval/CHANGELOG.md: times of day, source tags, the support premise, possible matches,
sections QA linked in past cases, and the category precedent note. Every relaxation has a test
showing the wrong fact is still caught."""

from app import config
from app.chunking import Chunk
from app.copilot import Context, DeviationDraft, assemble, build_contexts, software_check_text, support_query
from app.deviations import as_chunk, linked_sections, record_text
from app.qa import check_citation, claim_numbers, claim_times, numbers_supported
from app.retrieve import Hit

CASE = {"id": "NEW-901", "date_occurred": "2026-11-25", "area": "Compression Room 3", "equipment_id": "C-03",
        "product_code": "CTZ-10", "product": "Cetirizine 10 mg film-coated tablets", "batch_no": "CTZ-10-26131",
        "title": "Press used after clean hold expired",
        "description": "C-03 was cleaned on 21 Nov at 18:00 and used for batch CTZ-10-26131 on 25 Nov at 01:00, 79 hours later.",
        "immediate_action": "Compression stopped; QA informed."}
C0_TEXT = record_text(CASE)


def _past(pid, date, category="Method", severity="Major", linked=(("SOP-ENG-020", "6.3"),)):
    rec = {**CASE, "id": pid, "date_occurred": date, "category_6m": category, "severity": severity,
           "root_cause": "x", "capa": [], "linked_sop": [{"doc_id": d, "section": s} for d, s in linked]}
    return rec


def _sop(doc, section, text="x", doc_type="SOP"):
    return Chunk(chunk_id=f"{doc}#{section}", doc_id=doc, title="t", doc_type=doc_type, version="1",
                 status="Effective", effective_date="2026-01-01", section=section, heading=f"{section} Heading",
                 text=text, source_file="x")


# --- times of day ---

def test_a_time_from_the_record_is_supported_without_being_in_the_quote():
    quote = ["used for batch CTZ-10-26131 on 25 Nov"]
    assert claim_numbers("Batch CTZ-10-26131 was compressed at 01:00.") == []
    assert numbers_supported("Batch CTZ-10-26131 was compressed on 25 Nov at 01:00.", quote, [C0_TEXT])


def test_a_wrong_time_is_still_caught():
    quote = ["used for batch CTZ-10-26131 on 25 Nov"]
    assert not numbers_supported("Batch CTZ-10-26131 was compressed at 02:00.", quote, [C0_TEXT])
    assert claim_times("cleaned at 18:00, used at 1:00") == [(18, 0), (1, 0)]
    assert numbers_supported("It was used at 1:00.", quote, [C0_TEXT])  # same time as 01:00
    # a colon after the time is punctuation (NEW-002: "an alarm at 03:15: RH 55%"), seconds are not
    assert claim_times("an alarm at 03:15: RH 55%") == [(3, 15)]
    assert claim_times("logged 10:20:30") == []


def test_a_measured_value_next_to_a_time_must_still_be_in_the_quote():
    quote = ["used for batch CTZ-10-26131 on 25 Nov at 01:00"]
    assert not numbers_supported("At 01:00 the press had been idle for 79 hours.", quote, [C0_TEXT])
    assert numbers_supported("At 01:00 the press had been idle for 79 hours.", quote + ["79 hours later"], [C0_TEXT])


# --- source tags ---

def test_source_tags_are_not_values_but_values_beside_them_are():
    assert claim_numbers("Similar cases P1 and P2 were classified Major by QA (R0, S12).") == []
    assert claim_numbers("P1 recorded a 7 mm fragment.") == ["7"]
    assert claim_numbers("Press C-03 in Compression Room 3") == ["3"]  # not a tag; area handled by record phrases


# --- support check query ---

def test_support_query_drops_verified_identifiers_and_record_fields_only():
    sop = Hit(chunk=_sop("SOP-ENG-020", "6.3", "Clean hold time is 72 hours."))
    sources = {"C0": Hit(chunk=as_chunk(CASE)), "S1": sop}
    c0 = check_citation(type("C", (), {"source": "C0", "quote": "Compression stopped; QA informed."})(), sources)
    s1 = check_citation(type("C", (), {"source": "S1", "quote": "Clean hold time is 72 hours."})(), sources)
    q = support_query("Batch CTZ-10-26131 of Cetirizine 10 mg film-coated tablets on C-03 was stopped at 01:00.", [c0], sources)
    assert q == "Batch of on was stopped at 01:00"  # time and wording kept: they are what the quote must support
    # record fields are removed only when a deviation record is cited
    assert "Cetirizine 10 mg" in support_query("Cetirizine 10 mg tablets need a 72 hour limit.", [s1], sources)


# --- possible matches ---

class _StubRetriever:
    def __init__(self, hits, pool=()):
        self.hits, self.pool = hits, list(pool)

    def candidates(self, queries):
        return [list(self.hits) for _ in queries]

    def rerank(self, queries, cands):
        return [sorted(c, key=lambda h: h.rerank, reverse=True) for c in cands]


def _hist(rec, score):
    return Hit(chunk=as_chunk(rec), rerank=score)


def _contexts(hist_hits, pool=()):
    sop_pool = [_sop(d, s) for d, s in config.STANDING_SECTIONS + config.RECURRENCE_SECTIONS] + list(pool)
    return build_contexts([CASE], _StubRetriever([], sop_pool), _StubRetriever(hist_hits))[0]


def test_possible_matches_only_when_no_case_is_confirmed():
    strong, weak = _past("DEV-2026-100", "2026-10-21"), _past("DEV-2026-058", "2026-02-21")
    ctx = _contexts([_hist(strong, 0.9), _hist(weak, 0.6)])
    assert [h.chunk.doc_id for h in ctx.similar] == ["DEV-2026-100"] and ctx.possible == []
    ctx = _contexts([_hist(weak, 0.6), _hist(_past("DEV-2025-001", "2025-01-01"), 0.3)])
    assert ctx.similar == [] and [h.chunk.doc_id for h in ctx.possible] == ["DEV-2026-058"]


def test_a_possible_match_does_not_raise_severity_but_r0_says_what_follows():
    ctx = _contexts([_hist(_past("DEV-2026-058", "2026-02-21"), 0.6)])
    assert ctx.prior_in_window == [] and ctx.possible_in_window == ["DEV-2026-058"] and ctx.severity_floor is None
    text = software_check_text(ctx)
    assert "POSSIBLE matches" in text and "If QA confirms one is the same failure mode" in text
    assert ctx.sources()["P1"].chunk.doc_id == "DEV-2026-058"


def test_a_possible_match_adds_no_sections():
    weak = _past("DEV-2026-058", "2026-02-21", linked=(("SOP-QA-040", "6.2"),))
    ctx = _contexts([_hist(weak, 0.6)], pool=[_sop("SOP-QA-040", "6.2")])
    assert not any(h.extra.get("linked_by") for h in ctx.sop_hits)
    assert [(h.chunk.doc_id, h.chunk.section) for h in ctx.sop_hits] == config.STANDING_SECTIONS  # no CAPA rule


def test_a_match_after_the_event_is_never_shown():
    ctx = _contexts([_hist(_past("DEV-2026-120", "2026-12-01"), 0.95), _hist(_past("DEV-2026-121", "2026-12-02"), 0.6)])
    assert ctx.shown == []


# --- sections QA linked in past cases ---

def test_linked_sections_are_read_from_the_closed_record():
    assert linked_sections(as_chunk(_past("DEV-1", "2026-01-01", linked=(("SOP-QA-040", "6.2"), ("SOP-QA-001", "6.6")))).text) \
        == [("SOP-QA-040", "6.2"), ("SOP-QA-001", "6.6")]


def test_sections_linked_by_qa_are_added_once_and_marked():
    a = _past("DEV-2026-078", "2026-07-07", linked=(("SOP-QA-040", "6.2"), ("SOP-QA-001", "6.6")))
    b = _past("DEV-2025-039", "2025-11-13", linked=(("SOP-QA-040", "6.2"),))
    ctx = _contexts([_hist(a, 0.88), _hist(b, 0.87)], pool=[_sop("SOP-QA-040", "6.2"), _sop("SOP-QA-040", "6.3")])
    linked = [h for h in ctx.sop_hits if h.extra.get("linked_by")]
    assert [(h.chunk.doc_id, h.chunk.section, h.extra["linked_by"]) for h in linked] == \
        [("SOP-QA-040", "6.2", ["DEV-2026-078", "DEV-2025-039"])]
    # the standing section SOP-QA-001 6.6 is present once, as standing, not as linked
    assert [h.extra for h in ctx.sop_hits if (h.chunk.doc_id, h.chunk.section) == ("SOP-QA-001", "6.6")] == [{"standing": True}]


# --- category precedent ---

def _draft(category):
    return DeviationDraft.model_validate({
        "summary": [], "hypotheses": [], "most_likely_category_6m": category, "capa_ideas": [],
        "severity_suggestion": "Major",
        "severity_rationale": {"statement": "x", "citations": []},
        "governing_sop_citations": [], "no_specific_procedure": True})


def test_category_note_when_the_draft_differs_from_qa_on_every_shown_case():
    ctx = Context(CASE, [], [_hist(_past("DEV-2025-040", "2025-11-14"), 0.96),
                             _hist(_past("DEV-2026-068", "2026-05-01"), 0.96)], [], None)
    note = assemble(ctx, _draft("Machine"), {}).category_precedent_note
    assert "DEV-2025-040, DEV-2026-068 as Method" in note and "this draft says Machine" in note
    assert assemble(ctx, _draft("Method"), {}).category_precedent_note is None
    assert assemble(ctx, _draft("Undetermined"), {}).category_precedent_note is None


def test_no_category_note_when_qa_itself_disagreed():
    ctx = Context(CASE, [], [_hist(_past("DEV-1", "2026-01-01", category="Method"), 0.9),
                             _hist(_past("DEV-2", "2026-02-01", category="Machine"), 0.9)], [], None)
    assert assemble(ctx, _draft("Man"), {}).category_precedent_note is None
