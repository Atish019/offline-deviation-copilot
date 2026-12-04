from app import config
from app.chunking import chunk_document, load_corpus, section_matches


def test_corpus_chunks_are_unique_and_non_empty():
    chunks = load_corpus()
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.text.strip() and c.doc_id and c.section for c in chunks)
    assert all(len(c.text) <= config.CHUNK_MAX_CHARS + 200 for c in chunks)


def test_sop_sections_carry_control_metadata():
    chunks = chunk_document(config.SOP_DIR / "SOP-QA-001_v4_Deviation_Management.md")
    by_section = {c.section: c for c in chunks}
    c = by_section["6.3"]
    assert c.doc_id == "SOP-QA-001" and c.version == "4" and c.status == "Effective"
    assert c.label == "SOP-QA-001 v4, section 6.3"
    assert "6" not in by_section  # '## 6. Procedure' has no own text, only subsections


def test_superseded_version_is_marked():
    old = chunk_document(config.SOP_DIR / "SOP-PRD-011_v2_Wet_Granulation_and_Drying_SUPERSEDED.md")
    assert old and all(c.status == "Superseded" and not c.is_effective for c in old)
    hold = next(c for c in old if c.section == "6.4")
    assert "72 hours" in hold.text


def test_regulation_sections_are_numbered():
    cfr = chunk_document(config.REGULATION_DIR / "cfr21_part211.md")
    assert any(c.section == "211.192" for c in cfr)
    annex = chunk_document(config.REGULATION_DIR / "eu_gmp_annex11.md")
    audit = [c for c in annex if c.section == "9"]
    assert audit and "audit trail" in audit[0].text.lower()


def test_section_matching():
    assert section_matches("6.4", "6.4")
    assert section_matches("6.4.1", "6.4")
    assert not section_matches("6.40", "6.4")
    assert not section_matches("6", "6.4")
