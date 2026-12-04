# Data

**Everything company-side in this folder is SYNTHETIC. No client data.** The plant
("Meridian Oral Solids Plant"), its SOPs, equipment, batches and deviations are
invented for this demonstration. No public dataset of pharma deviations or CAPAs
exists, so the history was generated.

| Path | What | Origin |
|---|---|---|
| `sops/` | 11 effective SOPs + 1 superseded version (SOP-PRD-011 v2, 72 h hold time vs 48 h in v3) | Written for this project |
| `regulations/` | 21 CFR Part 211 and Part 11 (eCFR, 2026-12-02), EU GMP Annex 11 (2011) | Public sources; converted by `scripts/convert_regulations.py` |
| `deviations/history.jsonl` | 100 closed historical deviations | `scripts/generate_deviations.py`, fixed seed; SHA-256 in `MANIFEST.json` |
| `deviations/new_cases.jsonl` | 18 new deviations used only for evaluation | Hand-written, separately from the history and never used for prompt tuning |

## Design of the history

- Six planted recurrence patterns (for example punch wear on press C-02, dehumidifier
  DH-02 failures during monsoon, missed balance checks on BAL-07), with CAPAs that
  escalate from retraining to system fixes, as SOP-QA-002 section 6.4 requires.
- Distractors: events with the same symptom and a different cause (weight variation
  on C-01 from poor granule flow, not punch wear).
- SOP-QA-001 section 6.6 is applied: a repeat of the same root cause within 12 months
  is classified at least Major.
- Fields starting with `_` (the `_eval` block) are scoring labels only and must never be
  indexed or shown to the model.

## Regulation sources

- 21 CFR Parts 11 and 211: U.S. federal regulations, public domain, from the eCFR API.
- EU GMP Annex 11: EudraLex Volume 4, European Commission; reproduced with acknowledgement.
