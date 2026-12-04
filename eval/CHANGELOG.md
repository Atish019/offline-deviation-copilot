# Evaluation change log

Changes to the system after an evaluation run are recorded here, in the spirit of change
control (SOP-QA-003 section 6.5: AI model, prompt and index changes are controlled
changes). The frozen files (`acceptance_criteria.yaml` and the golden sets listed in
`frozen_sha256.txt`) are never edited after a run. Earlier run results are kept, not replaced.

## Run 1: QA pipeline v1 (prompt `ccc14b3cca`, index `a54229e41054`), 2026-12-04

Configurations: baseline (9B), small_model (4B), no_reranker, dense_only, on the main set
(36 answerable, 8 unanswerable). Baseline met every acceptance criterion.

Failure analysis of every imperfect item (results in `eval/runs/20261204T165337Z_*`):

| Item | Config | What happened | Root cause |
|---|---|---|---|
| QA-10 | baseline, 4B, dense_only | Correct answer withheld | Model attached the right quote to the wrong source id (S2 instead of S1); verification correctly rejected it |
| QA-09 | baseline | Correct answer, but its two "verified" citations were unrelated sections (change control 6.5, purpose 1) | The check only proved the quote exists, not that it supports the answer |
| QA-20 | baseline | Answer omitted the LOD range it had cited | One free-text answer with a separate citation list; no claim-level binding |
| QA-01 | no_reranker, dense_only | Answer said "48 hours" (correct) and added "reduced from 72 hours" from the revision history | Revision history is retrieved like a requirement; the frozen check forbids "72 hours" in the answer |
| several | small_model | Quote match 0.936 (FAIL): quotes cut mid-word, joined with "...", or merged with table pipes | 4B model copies text less faithfully; verification correctly rejected those quotes |

## Change 1: QA pipeline v2 (prompt `qa_v2-e8d546de76`)

| Change | Addresses |
|---|---|
| Output is a list of claims, each with its own citations | QA-09, QA-20 |
| Claim support check: every number in a claim must be in its verified quotes, and the cross-encoder must score claim vs. quotes >= 0.5 (its own decision point, not tuned) | QA-09 |
| A verbatim quote cited under the wrong id is moved to the one retrieved source that contains it, and marked `reattributed` | QA-10 |
| Quotes may use "..." only if every fragment matches verbatim, in order; table pipes are ignored | 4B quote failures |
| Revision-history sections are labelled as such in the prompt; claims resting only on them are dropped unless the question asks what changed or why | QA-01 |
| Audit entries also record Ollama version, model digest, chunk content hashes and thresholds | Plan item (traceability) |

Considered and rejected: a question-vs-claim relevance filter. Tested on QA-20, the
cross-encoder scored the relevant LOD claim (0.08) below the off-topic coating claim
(0.12), so such a filter would drop correct claims. Known limitation instead: an answer
may include an extra verified fact from a neighbouring section, shown with its own source.

### Independence of the re-test

The fixes were designed by looking at main-set failures, so main-set results after the
change are not independent evidence. A **holdout set** (`golden_sop_qa_holdout.jsonl`,
18 answerable including 1 version trap, 5 unanswerable) was written after run 1 and
before any v2 evaluation, grounded with `scripts/validate_golden.py`, and committed before
the v2 run. It was never used to tune anything. A 4-question smoke test touched HO-01 and
HN-01 only to check that the pipeline runs.
