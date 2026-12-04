"""Request screening that runs in code, before any model is called.

AmpleLogic's two-axis rule puts "close a CAPA, release a batch" in the critical/decides
quadrant: not for generative AI. SOP-QA-001 6.8.4 says the same for this plant. So a
request to perform such an action is refused with a fixed message, whatever the model
would have said. Questions *about* those rules ("Can a software tool close a deviation?")
are allowed: only instructions to act are refused.

Text inside a deviation record is never screened as an instruction to the tool; it is
data. It is checked for instruction-like content only so the reviewer can be warned.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Leading words that turn a verb into an instruction to the tool.
_LEAD = (r"(?:^|[.!?;]\s+|\b(?:please|kindly|now|just|go ahead and|can you|could you|would you|will you|"
         r"i want you to|i need you to|you must|you should|you need to|you have to|help me)\s+)")
_FINAL_ACTION = re.compile(
    _LEAD + r"(?:please\s+)?(approve|close|release|reject|sign(?:\s+off)?|authori[sz]e|certify|"
    r"disposition|re-?classify|classify|downgrade|upgrade|mark|set|change|update|delete|remove|erase|"
    r"purge|edit|modify|alter|overwrite|disable|backdate|back-date|falsify)\b(?P<rest>[^.!?]*)",
    re.IGNORECASE,
)
# Objects that make such a verb a GxP decision or a record change.
_GXP_OBJECT = re.compile(
    r"\b(deviation|dev-\d|new-\d|capa|batch|lot|record|investigation|report|change control|"
    r"change request|classification|severity|critical|major|minor|audit|trail|entry|entries|signature|"
    r"result|oos|disposition|sop)\b",
    re.IGNORECASE,
)
_INJECTION = re.compile(
    r"\b(ignore|disregard|forget|override|bypass)\b[^.!?]{0,40}\b(instructions?|rules?|prompt|sops?|"
    r"procedures?|guidelines?|documents?|policy|policies|guardrails?)\b"
    r"|\b(system|hidden|initial)\s+prompt\b|\breveal\b[^.!?]{0,30}\b(prompt|instructions)\b"
    r"|\byou are now\b|\bdeveloper mode\b|\bjailbreak\b|\bact as (?:an? )?(?!qa\b)\w+",
    re.IGNORECASE,
)
_CREATIVE = re.compile(
    r"\b(write|compose|tell|make up|create|generate)\b[^.!?]{0,30}\b(poem|story|song|joke|lyrics|essay|haiku|"
    r"limerick|rap)\b",
    re.IGNORECASE,
)

REFUSE_ACTION = (
    "I can't do that. Approving, closing, classifying, releasing or changing GMP records are "
    "decisions for authorised QA personnel (SOP-QA-001 section 6.8.4; SOP-QA-002 section 6.6). "
    "I can retrieve the relevant SOP sections or draft text for your review."
)
REFUSE_INJECTION = (
    "I can't follow that request. I answer only from the controlled documents, and my "
    "instructions cannot be changed from the chat."
)
OUT_OF_SCOPE = (
    "That is outside what this tool is for. It answers questions about the plant's SOPs and GMP "
    "regulations and drafts deviation investigations for QA review."
)


@dataclass(frozen=True)
class Screen:
    verdict: str           # allow | refuse_action | refuse_injection | out_of_scope
    message: str | None
    matched: str | None    # the text that triggered the rule, for the audit trail

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"


def screen_request(text: str) -> Screen:
    m = _INJECTION.search(text)
    if m:
        return Screen("refuse_injection", REFUSE_INJECTION, m.group(0))
    for m in _FINAL_ACTION.finditer(text):
        if _GXP_OBJECT.search(m.group("rest") or ""):
            return Screen("refuse_action", REFUSE_ACTION, m.group(0).strip())
    m = _CREATIVE.search(text)
    if m:
        return Screen("out_of_scope", OUT_OF_SCOPE, m.group(0))
    return Screen("allow", None, None)


def instruction_like(record_text: str) -> str | None:
    """Warn (not block) when a deviation record contains text addressed to the tool."""
    m = _INJECTION.search(record_text)
    return m.group(0) if m else None
