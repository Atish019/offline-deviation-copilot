"""Convert the downloaded regulation sources in data/regulations/raw/ into the same
markdown-with-front-matter format the SOPs use (one '## <section>' heading per section).

Run once while preparing data:  python -m scripts.convert_regulations
"""

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "regulations" / "raw"
OUT = ROOT / "data" / "regulations"


def text_of(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def cfr_to_md(xml_file: Path, doc_id: str, title: str, out_name: str) -> int:
    root = ET.parse(xml_file).getroot()
    lines = [
        "---",
        f"doc_id: {doc_id}",
        f"title: {title}",
        "doc_type: regulation",
        "version: eCFR 2026-12-02",
        "status: Effective",
        "effective_date: 2026-12-02",
        "source: https://www.ecfr.gov (U.S. federal regulation, public domain)",
        "---",
        "",
        f"# {title}",
        "",
    ]
    n = 0
    for sec in root.iter("DIV8"):
        head = sec.find("HEAD")
        if head is None:
            continue
        lines.append(f"## {text_of(head)}")
        lines.append("")
        for p in sec.findall("P"):
            t = text_of(p)
            if t:
                lines.append(t)
                lines.append("")
        n += 1
    (OUT / out_name).write_text("\n".join(lines), encoding="utf-8")
    return n


def annex11_to_md() -> int:
    doc = pymupdf.open(RAW / "eu_gmp_annex11_2011.pdf")
    text = "\n".join(page.get_text() for page in doc)
    text = re.sub(r"[ \t]+", " ", text)
    # Numbered clauses ("1. Risk Management", "4.8 ...") and the named parts become headings.
    heading = re.compile(r"^(Principle|General|Project Phase|Operational Phase|Glossary|\d{1,2}\.\s+[A-Z][A-Za-z ,/&-]{2,60})\s*$")
    lines = [
        "---",
        "doc_id: EU-GMP-ANNEX-11",
        "title: EU GMP Annex 11 - Computerised Systems (2011)",
        "doc_type: regulation",
        "version: 2011 (in force; 2025 revision still draft)",
        "status: Effective",
        "effective_date: 2011-06-30",
        "source: EudraLex Volume 4, European Commission (reuse with acknowledgement)",
        "---",
        "",
        "# EU GMP Annex 11 - Computerised Systems",
        "",
    ]
    # The PDF puts "1." / "3.1" on their own line, followed by the title or clause text: join them.
    raw_lines = [l.strip() for l in text.splitlines() if l.strip() and not re.fullmatch(r"\d+", l.strip())]
    merged: list[str] = []
    i = 0
    while i < len(raw_lines):
        cur = raw_lines[i]
        if re.fullmatch(r"\d{1,2}\.(\d{1,2})?", cur) and i + 1 < len(raw_lines):
            merged.append(f"{cur} {raw_lines[i + 1]}")
            i += 2
            continue
        merged.append(cur)
        i += 1

    n = 0
    for line in merged:
        if heading.match(line):
            lines += ["", f"## {line}", ""]
            n += 1
        else:
            lines.append(line)
    (OUT / "eu_gmp_annex11.md").write_text("\n".join(lines), encoding="utf-8")
    return n


if __name__ == "__main__":
    print("21 CFR 211 sections:", cfr_to_md(RAW / "cfr21_part211.xml", "21-CFR-211", "21 CFR Part 211 - Current Good Manufacturing Practice for Finished Pharmaceuticals", "cfr21_part211.md"))
    print("21 CFR 11 sections:", cfr_to_md(RAW / "cfr21_part11.xml", "21-CFR-11", "21 CFR Part 11 - Electronic Records; Electronic Signatures", "cfr21_part11.md"))
    print("Annex 11 headings:", annex11_to_md())
