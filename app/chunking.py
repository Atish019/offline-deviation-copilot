"""Turn controlled documents (SOPs, regulations) into section-level chunks.

One chunk = one numbered section (## / ### / ####), so a citation always points at a
section a QA person can open. Each chunk carries the document's control metadata
(doc_id, version, status, effective date), which retrieval uses to serve only the
effective version. Sections longer than CHUNK_MAX_CHARS are split at paragraph breaks
and keep the same section number.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

from app import config

HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
NUMBERED = re.compile(r"^(?:§\s*)?(\d+(?:\.\d+)*)\.?\s+(.*)$")
_FRAMING = re.compile(r"^\s*(?:§\s*)?[\d.]*\s*(purpose|scope|references|revision history)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    doc_type: str
    version: str
    status: str
    effective_date: str
    section: str
    heading: str
    text: str
    source_file: str

    @property
    def label(self) -> str:
        """How the chunk is cited to a person: 'SOP-QA-001 v4, section 6.3',
        '21-CFR-211 § 211.192', 'EU-GMP-ANNEX-11 section 9'."""
        if self.doc_type == "deviation":
            return f"{self.doc_id} ({self.effective_date})"
        if self.doc_type == "software_check":
            return "Software check: similar cases and recurrence"
        if self.doc_type == "SOP":
            return f"{self.doc_id} v{self.version}, section {self.section}"
        if self.doc_id.startswith("21-CFR"):
            return f"{self.doc_id} § {self.section}"
        return f"{self.doc_id} section {self.section}"

    @property
    def is_effective(self) -> bool:
        return self.status == "Effective"

    @property
    def is_history(self) -> bool:
        """A revision-history section: what changed in the past, not a current requirement."""
        return "revision history" in self.heading.lower()

    @property
    def sets_requirements(self) -> bool:
        """False for sections that frame a document but require nothing: purpose, scope,
        references, revision history. They name the rooms and equipment the document covers,
        so they match almost any deviation text, yet can never be the requirement not met."""
        return not _FRAMING.match(self.heading)

    def embed_text(self) -> str:
        return f"{self.title}\n{self.heading}\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    if not text.startswith("---"):
        return {}, text
    head, body = text[3:].split("---", 1)
    meta = {}
    for line in head.strip().splitlines():
        key, _, value = line.partition(":")
        meta[key.strip()] = value.strip()
    return meta, body


def _split_long(body: str, limit: int) -> list[str]:
    if len(body) <= limit:
        return [body]
    parts, current = [], ""
    for para in re.split(r"\n\s*\n", body):
        if current and len(current) + len(para) + 2 > limit:
            parts.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        parts.append(current)
    return parts


def chunk_document(path: Path) -> list[Chunk]:
    meta, body = parse_front_matter(path.read_text(encoding="utf-8"))
    for required in ("doc_id", "title", "version", "status"):
        if required not in meta:
            raise ValueError(f"{path.name}: front matter is missing '{required}'")

    sections: list[tuple[str, str, list[str]]] = []  # (section, heading line, body lines)
    current: tuple[str, str, list[str]] | None = None
    for line in body.splitlines():
        m = HEADING.match(line)
        if m and len(m.group(1)) >= 2:
            title = m.group(2)
            num = NUMBERED.match(title)
            section = num.group(1) if num else title
            current = (section, line.lstrip("# ").strip(), [])
            sections.append(current)
        elif m:  # the H1 document title: not content
            continue
        elif current is not None:  # text before the first section (cover page) is skipped
            current[2].append(line)

    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for section, heading, lines in sections:
        text = "\n".join(lines).strip()
        if not text:  # a parent heading whose content lives in its subsections
            continue
        parts = _split_long(text, config.CHUNK_MAX_CHARS)
        for i, part in enumerate(parts, 1):
            base = f"{path.stem}#{section}" + (f"/p{i}" if len(parts) > 1 else "")
            seen[base] = seen.get(base, 0) + 1
            chunk_id = base if seen[base] == 1 else f"{base}~{seen[base]}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    doc_type=meta.get("doc_type", ""),
                    version=meta["version"],
                    status=meta["status"],
                    effective_date=meta.get("effective_date", ""),
                    section=section,
                    heading=heading,
                    text=f"{heading}\n\n{part}",
                    source_file=str(path.relative_to(config.PROJECT_ROOT)),
                )
            )
    return chunks


def load_corpus() -> list[Chunk]:
    chunks: list[Chunk] = []
    for folder in (config.SOP_DIR, config.REGULATION_DIR):
        for path in sorted(folder.glob("*.md")):
            chunks.extend(chunk_document(path))
    return chunks


def section_matches(chunk_section: str, wanted: str) -> bool:
    """'6.4' matches chunk sections '6.4' and '6.4.1', not '6.40'."""
    return chunk_section == wanted or chunk_section.startswith(wanted + ".")
