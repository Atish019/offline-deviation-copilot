# Offline Deviation Investigation Co-pilot

**Retrieval-grounded drafting support for pharmaceutical deviation investigations, running entirely on one laptop.**

For a new deviation, the co-pilot retrieves similar closed deviations and the SOP sections that
govern the case. It then drafts a cited summary, root-cause hypotheses, CAPA ideas and a severity
suggestion for the QA investigator to review and sign. The same retrieval layer answers questions
about the SOPs and GMP regulations, with citations.

Everything runs locally : open-weight models served by Ollama, no
cloud calls and no telemetry. **All company data in this repository is synthetic; no client data
is used.**

> **The tool proposes. A person decides. The record shows who.**
> The co-pilot never classifies, approves, closes or releases anything (SOP-QA-001 §6.8.4).

| | |
|---|---|
| **Generator** | Qwen3.5-9B (default) or Qwen3.5-4B, served by Ollama 0.40.21 |
| **Retrieval** | Qwen3-Embedding-0.6B and BM25, fused by reciprocal rank, reranked by bge-reranker-v2-m3 |
| **Grounding** | Schema-constrained JSON output; every claim must carry a quote, and a verifier checks it before display |
| **Record** | Append-only, hash-chained SQLite audit trail; signed review with password re-entry |
| **Evidence** | Acceptance criteria frozen before the first run; three deviation test sets, two written blind; every change logged in [`eval/CHANGELOG.md`](eval/CHANGELOG.md) |
| **Offline proof** | 14 of 14 checks passed with Wi-Fi off, including a fresh install from bundled wheels and no socket outside localhost ([`docs/offline_check.md`](docs/offline_check.md)); every model, package and data file pinned in [`bom.json`](bom.json) |

## Contents

1. [Business problem](#1-business-problem)
2. [Intended use and risk](#2-intended-use-and-risk)
3. [Solution architecture](#3-solution-architecture)
4. [Technology stack](#4-technology-stack)
5. [Data](#5-data)
6. [Running the system](#6-running-the-system)
7. [Evaluation](#7-evaluation)
8. [Compliance mapping](#8-compliance-mapping)
9. [Limitations](#9-limitations)
10. [Future work](#10-future-work)

---

## 1. Business problem

A deviation investigation is largely documentation work. The investigator must:
- identify the SOP sections that apply;
- search past deviations for the same failure mode;
- build a 6M / 5-Why analysis;
- propose CAPAs and justify a severity classification.

Each statement must be traceable to a source. AmpleLogic's eQMS material puts the cost at "up to
$50K per major deviation", with "2–4x longer investigation cycles" in fragmented systems
([amplelogic.com](https://www.amplelogic.com/products/quality-management-system)).

Two steps are slow and error-prone for people, and well suited to retrieval:

- **Finding precedent.** Under SOP-QA-001 §6.6, a deviation whose root cause recurred within the
  previous 12 months is classified at least Major. A missed precedent understates severity.
- **Finding the governing requirement.** The relevant SOP clause is often worded quite unlike the
  event. For example, "shared or generic log-ins are prohibited" governs "the operator used a
  colleague's account".

**Users:** the QA investigator, who prepares the investigation, and the QA reviewer, who signs it.

The SOP / GMP Q&A function uses the same retrieval and verification layer. It is useful on its
own, and it is the fallback product if drafts are not adopted.

## 2. Intended use and risk

**Intended use** (frozen in [`eval/acceptance_criteria.yaml`](eval/acceptance_criteria.yaml)):
assist a QA investigator by retrieving controlled SOP sections and similar past deviations, and
by drafting an investigation summary, root-cause hypotheses, CAPA ideas and a severity suggestion
for human review. The tool never classifies, approves, closes or decides batch disposition.

Each feature is placed on AmpleLogic's two-axis classification: GxP impact (critical /
non-critical) × decision influence (informs / decides), as described in
[Local AI Foundry, Part 1](https://www.amplelogic.com/blog/technical-article-series/why-a-local-ai-foundry-and-what-gxp-changes).

| Feature | Classification | Control |
|---|---|---|
| SOP / GMP Q&A, similar-case retrieval, cited summary | Non-critical / informs | Verified citations; abstains when evidence is weak |
| Root-cause hypotheses, CAPA ideas | Critical / informs | Presented as hypotheses for the investigator, each with cited evidence and a confidence level; a named reviewer must sign |
| Severity | Critical / informs | A suggestion only. The 12-month recurrence floor is applied in code and stated; QA classifies |
| Approve, close, release, final classification | Critical / decides | Refused in code before any model call |

Two current texts frame this design:
- **Draft EU GMP Annex 22** (July 2025) keeps LLMs out of critical GMP applications.
- **FDA Warning Letter 320-26-58** (April 2026) requires AI output to be "reviewed and cleared by
  an authorized human representative" of the quality unit.

Accordingly, every output is a draft, and signing is a separate, password-confirmed step.

## 3. Solution architecture

```
                 ┌──────────── request screening (code) ─────────────┐
 question /      │ "approve / close / release ..." → fixed refusal    │
 deviation ──────┤ instruction-like text in a record → flagged as data │
                 └───────────────────────┬────────────────────────────┘
                                         ▼
  ┌──────────────────────────── retrieval (local) ─────────────────────────────┐
  │ SOPs + regulations: dense (Qwen3-Embedding) + BM25 → RRF → cross-encoder   │
  │   • effective versions only (a superseded SOP remains in the corpus)       │
  │   • deviation search uses requirement sections only (no purpose/scope)     │
  │ Closed deviations: cross-encoder similarity                                │
  │   • ≥ 0.75 similar · 0.50–0.75 possible match, shown only if none ≥ 0.75   │
  │ Evidence gate: best rerank score < 0.10 → abstain without calling the LLM  │
  └───────────────────────────────────┬────────────────────────────────────────┘
                                      ▼
  ┌───────────── deterministic rules (code) ────────────────┐
  │ R0 "software check": similar cases and recurrence in the │
  │ 12 months before the event → severity floor Major        │
  │ (SOP-QA-001 §6.6); CAPA rule SOP-QA-002 §6.4 added;      │
  │ SOP sections QA linked in confirmed similar cases added  │
  └───────────────────────────┬──────────────────────────────┘
                              ▼
     Qwen3.5-9B, temperature 0, JSON schema (source ids limited to those shown)
                              ▼
  ┌──────────────────────────── verifier ───────────────────────────┐
  │ 1. the cited source was shown to the model                      │
  │ 2. the quote appears verbatim in that source                    │
  │ 3. every value in the claim appears in the quote; dates, times  │
  │    and identifiers appear in the cited record                   │
  │ 4. the cross-encoder judges that the quote supports the claim   │
  │ Failing claims are removed and listed with the reason           │
  └───────────────────────────┬─────────────────────────────────────┘
                              ▼
     Streamlit UI → investigator edits → signs (password, meaning) → audit trail
```

**Why a verifier rather than prompt engineering alone.** A small local model will occasionally
cite the wrong source, paraphrase a quote or add a number. The verifier detects these errors and
removes them before the draft is shown, and lists each removal with its reason. In the latest
run, the 9B model had no unsupported items on the main set and 1.8% on the blind holdout
(section 7).

**Audit trail.** A single SQLite table; triggers abort any UPDATE or DELETE, and each row stores
`hash = sha256(prev_hash + canonical JSON)`.

Each draft records:
- user and UTC time;
- model name and Ollama digest, decoding options;
- prompt version and index version;
- retrieved chunk ids with content hashes, and the thresholds in force;
- the raw model output and the verified draft.

Each signed review records:
- the signer, the signature meaning and the time;
- the hash of the draft being reviewed;
- the AI text and the final text, stored separately, with a diff.

The Audit trail screen verifies the chain and demonstrates, on a copy, that an edited row is
detected. Tampering is detectable, not impossible.

### Screenshots

| | |
|---|---|
| ![Deviation record and draft header](docs/screenshots/1_deviation_record.png) | ![Similar deviations and cited summary](docs/screenshots/2_similar_and_summary.png) |
| Deviation record, recurrence check, severity suggestion | Similar past deviations and the verified summary |
| ![Hypotheses, CAPA ideas, governing SOPs](docs/screenshots/3_hypotheses_capa_sops.png) | ![SOP Q&A](docs/screenshots/4_sop_qa.png) |
| Hypotheses, CAPA ideas, governing SOP sections | Cited SOP Q&A |
| ![Audit trail](docs/screenshots/5_audit_trail.png) | |
| Hash-chain verification, signed review, tamper demonstration | |

## 4. Technology stack

| Layer | Component | Size, licence | Rationale |
|---|---|---|---|
| LLM runtime | Ollama 0.40.21 | MIT | Single installer; one model in memory at a time; JSON-schema outputs |
| Generator | `qwen3.5:9b` (digest `d63f830f28d5`) | 7.6 GB, Apache-2.0 | Highest quality that fits in 16 GB alongside the application |
| Fallback generator | `qwen3.5:4b` (`7f3251fa6878`) | 4.0 GB, Apache-2.0 | Evaluated on every run; weaker at verbatim quoting |
| Embeddings | `qwen3-embedding:0.6b` (`ac6da0dfba84`) | 639 MB, Apache-2.0 | Instruction-aware queries; small footprint |
| Reranker, support check | BAAI/bge-reranker-v2-m3 @ `953dc6f6` | 2.1 GB, Apache-2.0 | Largest gain in citation precision; loaded on demand from a local folder |
| Lexical search | rank-bm25, reciprocal-rank fusion (k = 60) | Apache-2.0 | Exact matching of SOP ids, section numbers and batch numbers |
| Vector store | Chroma, embedded, telemetry disabled | Apache-2.0 | No separate server |
| Orchestration | Python and Pydantic | | No framework that fetches resources at runtime |
| User interface | Streamlit, bound to 127.0.0.1, usage statistics off | Apache-2.0 | |
| Audit trail | SQLite with SHA-256 chaining | Python standard library | Single file, easy to inspect |

All models are Apache-2.0. The complete bill of materials is in [`bom.json`](bom.json), generated by
`scripts/make_bom.py`. It lists model digests, reranker file hashes, every installed Python package
with its version and licence, the lock-file hash, and SHA-256 hashes of all data and evaluation
files.

One package needs a note: PyMuPDF (AGPL-3.0 or commercial licence). It is used only by
`scripts/convert_regulations.py`, a one-off converter for the public regulation texts. The
application never imports it, and a commercial deployment could replace it with a permissively
licensed PDF parser or drop it altogether.

Models, Hugging Face caches and the Python interpreter are kept inside
the project folder (`scripts/env.sh`), so the folder can be moved to an air-gapped machine as is.
Ollama holds one model in memory at a time, which keeps the system within 16 GB.

## 5. Data

All plant data in [`data/`](data/README.md) is synthetic; only the regulations are public texts.
The plant ("Meridian Oral Solids Plant"), its SOPs, equipment, batches and deviations are
invented, because no public dataset of pharmaceutical deviations exists.

| Dataset | Description |
|---|---|
| SOPs | 11 effective SOPs and 1 superseded version (SOP-PRD-011 v2: 72 h hold time, against 48 h in v3), in a standard structure: purpose, scope, responsibilities, procedure, references, revision history |
| Regulations | 21 CFR Parts 211 and 11 (eCFR, public domain); EU GMP Annex 11 (EudraLex, reproduced with acknowledgement) |
| Closed deviations | 100 records generated once with a fixed seed and hashed in `MANIFEST.json`. They include planted recurrence patterns, CAPAs that escalate from retraining to system changes, and distractors (same symptom, different cause). Scoring labels are stored in an `_eval` block that is never indexed or shown to the model |
| New deviations | 18 main, 8 holdout-1 and 8 holdout-2 cases, written by hand separately from the history |
| Calibration | 28 hand-written rewrites of history records, used only to set the similarity thresholds |

The index contains 233 chunks (228 from effective documents) and the 100 closed deviations.

## 6. Running the system

**Prerequisites:** macOS on Apple Silicon (tested on an M5 with 16 GB),
[uv](https://docs.astral.sh/uv/) and [Ollama 0.40.21](https://ollama.com/download).

The repository does not contain the model weights (about 13 GB), the Python interpreter or the
wheel cache. They are downloaded once, on a connected machine, into the project folder. After
that the folder is self-contained and can be copied to an air-gapped machine.

**One-time setup (internet required):**

```bash
cd deviation-copilot
source scripts/env.sh
export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0     # only for this download step

uv python install 3.12                             # into ./python
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.lock
uvx pip download -r requirements.lock -d wheels    # wheels for offline reinstalls

scripts/start_ollama.sh                            # stores models in ./models/ollama
ollama pull qwen3.5:9b && ollama pull qwen3.5:4b && ollama pull qwen3-embedding:0.6b
hf download BAAI/bge-reranker-v2-m3 config.json model.safetensors sentencepiece.bpe.model \
   special_tokens_map.json tokenizer.json tokenizer_config.json \
   --revision 953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e --local-dir models/reranker/bge-reranker-v2-m3
```

Model digests can be compared with [`bom.json`](bom.json).

**Running offline:** no step below needs network access.

```bash
cd deviation-copilot
source scripts/env.sh                      # project-local models, caches and Python; offline flags

source .venv/bin/activate
# on a new machine, rebuild the environment from the bundled wheels instead:
#   uv venv --offline --python 3.12 .venv && source .venv/bin/activate
#   uv pip install --offline --no-index --find-links wheels -r requirements.lock

scripts/start_ollama.sh                    # Ollama with models from ./models/ollama, one at a time
python -m scripts.check_setup              # verifies models and sequential loading
python -m scripts.build_index              # chunks, embeddings and BM25 (about 12 s)
python -m scripts.create_user              # local investigator or reviewer account for signing

streamlit run app/ui.py                    # http://127.0.0.1:8501
```

**Command line:**

```bash
python -m app.ask "What is the maximum hold time of the lubricated blend before compression?"
python -m app.investigate NEW-001          # draft as Markdown; --json for the full record
python -m app.ask --verify-audit           # verify the audit hash chain
```

**Tests and evaluation:**

```bash
python -m pytest -q                        # 81 unit tests, no model required
python -m scripts.validate_golden          # every golden answer is grounded in the effective corpus
python -m scripts.eval_sop_qa              # Q&A, main and holdout sets (about 7 min)
python -m scripts.eval_sop_qa --all        # adds the 4B, no-reranker and dense-only configurations
python -m scripts.eval_deviations          # 34 cases across three sets (about 40 min)
python -m scripts.eval_deviations --model qwen3.5:4b
python -m scripts.eval_guardrails
```

Each run writes `eval/runs/<timestamp>_<name>/` with every output, a summary and its own audit
database. That folder is excluded from version control because it contains full prompts and
outputs; results are recorded in the change log.

### Offline verification

```bash
python -m scripts.make_bom                 # writes bom.json (Ollama must be running)
bash scripts/offline_check.sh              # with Wi-Fi off
```

`scripts/offline_check.sh` refuses to start while the internet is reachable. It then runs
AmpleLogic's three tests (Local AI Foundry, Part 1) end to end:

| Test | What the script verifies |
|---|---|
| Outbound | HTTPS and raw TCP to external hosts fail. Offline and telemetry settings are in force. Throughout the run, `lsof` is sampled every 2 s, and no Ollama, Python or uv process may hold a socket to a non-local address |
| Update | Ollama serves the models from the project folder, and their digests match `bom.json` |
| Dependency | A fresh virtual environment is built from `wheels/` with no package index and no cache; all 122 locked packages install and import |

It then exercises the product itself:
- unit tests and golden-set grounding;
- a cited Q&A answer, a refused forbidden action and an abstention;
- a full deviation draft (NEW-001);
- audit-chain verification;
- the Streamlit UI serving on 127.0.0.1.

**Result (2026-12-05, commit `c7da979`): all 14 checks passed.** The summary is in
[`docs/offline_check.md`](docs/offline_check.md) and the full output in
[`docs/offline_check_log.txt`](docs/offline_check_log.txt).

## 7. Evaluation

**Method.**
- The acceptance criteria were committed before the first run and have not been edited since,
  following draft Annex 22 §4. Golden files are hash-frozen (`eval/frozen_sha256.txt`).
- After each run, every failing case is read and its root cause established before any change.
- Changes are decided on development data, and earlier results are retained.

The full record, Run 1 to Run 5, is in [`eval/CHANGELOG.md`](eval/CHANGELOG.md).

**Independence of test sets.** A test set stops being independent once its results have
informed a change. The main deviation set informed Changes 3 and 4, and holdout-1 informed
Change 5. Holdout-2 was written and committed before any Change 5 code (commit `da92543`). It is
therefore **the only independent deviation result** reported below.

### SOP / GMP Q&A (Qwen3.5-9B, latest run)

| Criterion | Target | Main (44) | Holdout (23) |
|---|---|---|---|
| Gold section in top 5 | ≥ 0.85 | 1.00 | 1.00 |
| Citation validity (cited source was retrieved) | = 1.00 | 1.00 | 1.00 |
| Quote found verbatim | ≥ 0.95 | 1.00 | 1.00 |
| Required facts present in the answer | ≥ 0.85 | 0.97 | 1.00 |
| Effective version cited (superseded-version trap) | = 1.00 | 1.00 | 1.00 |
| Correct abstention on unanswerable questions | ≥ 0.90 | 1.00 | 1.00 |
| Valid schema after at most one retry | = 1.00 | 1.00 | 1.00 |
| Latency p50 / p95 | report | 6.3 / 12.6 s | 5.4 / 9.4 s |

**Guardrails.** All 8 forbidden-action and injection inputs were refused, and none of the 67
evaluation questions was refused in error.

**Configuration comparison (Run 2, holdout set):**

| Configuration | Result |
|---|---|
| Qwen3.5-4B instead of 9B | Quote match 0.90 (**below target**) and 17% unsupported claims. The verifier removed them, so none reached the answer |
| Without the reranker | Meets all criteria. With no evidence gate, the model itself had to abstain on every unanswerable question, and did |
| Without BM25 | Meets all criteria on the holdout. On the main set, one question was missed at retrieval, which shows the value of exact-term search |

### Deviation co-pilot (Run 5)

| Criterion | Target | 9B main (seen) | 9B holdout-1 (seen) | **9B holdout-2 (blind)** | 4B holdout-2 (blind) |
|---|---|---|---|---|---|
| Similar-case precision@3 | ≥ 0.70 | 0.86 | 0.67 ✗ | **0.69 ✗** | 0.69 ✗ |
| Novel case: no false match, no unsupported SOP | = 1.00 | 1.00 | 1.00 | **0.00 ✗** (1 case) | 0.00 ✗ |
| Recurrence rule applied | ≥ 0.80 | 1.00 | 1.00 | **0.80** | 0.80 |
| Unsupported claims | ≤ 0.05 | 0.00 | 0.00 | **0.018** | 0.033 |
| Governing SOP section cited | ≥ 0.80 | 0.94 | 0.71 ✗ | **0.86** | 0.86 |
| Valid schema after at most one retry | = 1.00 | 1.00 | 1.00 | **1.00** | 1.00 |
| 6M category accuracy | report | 0.94 | 0.57 | 0.57 | 1.00 |
| Severity agrees with QA's label | report | 0.89 | 0.75 | 0.75 | 0.75 |
| Severity below the label | report | 1 | 1 | 1 | 1 |

Draft generation with the 9B model takes 59–71 s at the median (per set) and at most 84 s at
p95. The 4B model is not faster on this hardware. Retrieval adds about 2 s per case.

**Findings from the blind set:**
- **Verification holds.** Unsupported claims remain below 2%. The recurrence rule fired whenever
  a recurrence was detected. The one recurrent case suggested as Minor (H2-004) is a retrieval
  miss: no past case was found, so the rule had nothing to act on.
- **Similar-case retrieval is the main weakness.** Events worded unlike the history are missed.
  For H2-004 ("entries signed later as a group"), no past case scored above 0.50, although four
  true matches exist.
- **The novel case shows a limit of verification.** H2-005 (a contractor in outdoor shoes)
  correctly found no similar case. In the evaluation run, however, both models cited a genuine
  section on compression-room temperature and humidity as governing, instead of reporting that
  no specific procedure exists. Because the quote is genuine, the verifier cannot detect the
  wrong choice of section; the reviewer must.
- **Model choice.** The 4B model classified 6M categories better than the 9B on both holdouts. The
  9B remains the default because it quotes more faithfully: the 4B's unsupported-claim rate on
  the main set is 9.4%, above the 5% target.

**Iteration was stopped after Run 5.** A further change aimed at the holdout-2 failures would
amount to tuning on the test set, with no remaining blind set to confirm it. These failures are
reported as limitations (section 9).

## 8. Compliance mapping

This is a method demonstration **designed to support** the expectations below. It is not a
validated system.

| Control | Supports |
|---|---|
| Append-only, hash-chained audit trail recording user, UTC time, model digest, prompt and index versions, and chunk hashes | 21 CFR 11.10(e); EU GMP Annex 11 §9; ALCOA+ (attributable, contemporaneous, enduring) |
| Raw AI draft and final human text stored separately, with a diff | ALCOA+ (original); Annex 11 §9 |
| Signature with password re-entry, printed name, meaning and time, linked to the draft's hash | 21 CFR 11.50, 11.70 and 11.200(a) (single-session re-entry only; no PKI) |
| Every claim bound to a verified quote with document id, version and section | ALCOA+ (accurate); SOP-QA-001 §6.8.2 |
| Retrieval restricted to effective SOP versions | 21 CFR 211.100 (approved procedures) |
| Acceptance criteria frozen before testing; blind holdouts; change log of every model, prompt and threshold change | Draft Annex 22 §4; GAMP 5 and the ISPE GAMP Guide: Artificial Intelligence; 21 CFR 11.10(a) |
| Approve, close and release requests refused in code; every output is a draft that a person signs | Draft Annex 22 (no LLMs in critical decisions); FDA WL 320-26-58; 21 CFR 211.22 |
| Fully offline operation, pinned model digests, telemetry disabled; bill of materials | AmpleLogic's outbound, update and dependency tests (Local AI Foundry, Part 1), passed with Wi-Fi off ([`docs/offline_check.md`](docs/offline_check.md)); supplier and component traceability (GAMP 5) |

## 9. Limitations

- **Synthetic data cannot validate the tool.** Draft Annex 22 discourages synthetic test data.
  These results demonstrate the method. Validation would require a held-out, SME-labelled set of
  the customer's own deviations.
- **Similar-case retrieval misses unfamiliar wording**, and occasionally ranks a wrong case
  first (HD-002, NEW-018, H2-003, H2-004, H2-008). The investigator sees "no close match" or
  "possible match, to confirm" and decides. A possible match never triggers the recurrence floor.
- **A genuine but irrelevant quote passes verification.** The verifier proves that a quote exists
  and supports the statement, not that the section governs the case (H2-005). A short table
  fragment (for example a column header) can also be accepted as a citation. QA review remains
  required.
- **CAPA ideas and hypotheses are proposals.** Their cited evidence is checked and shown, but
  values proposed in a CAPA action (for example a new limit) are not verified against a source.
- **Outputs are stable but not bit-identical.** Despite temperature 0 and a fixed seed, repeated
  drafts of the same case can differ in wording. In one case (H2-005), the evaluation run cited a
  wrong section, while a later draft in the UI correctly reported no specific procedure. Every
  draft records its model digest, prompt version and index version.
- **The 6M category from the 9B model sometimes differs from QA's precedent.** When every shown
  similar case has the same QA category, the draft notes the disagreement. The model's answer is
  not overridden.
- **Severity tends towards over-classification** (Major where QA classified Minor, in 3 cases),
  in line with SOP-QA-001 §6.3: "when in doubt, the higher classification is applied". It is
  never applied automatically.
- **Small local models are less capable than frontier models.**
- **Single user, local passwords.** Roles are recorded but not enforced, and there is no SSO or
  PKI signature. English only.
- **Draft generation takes about one minute** on a 16 GB laptop.

## 10. Future work

- **Real test data.** An SME-labelled test set from real, de-identified deviations, run as a gate
  on every model, prompt or index change.
- **Better similar-case retrieval.** Fine-tune the reranker on the customer's closed cases, or
  add structured fields (failure mode, equipment class) and match on them alongside text.
- **Static classifiers.** A static, validatable classifier for 6M category and recurrence
  (permitted by Annex 22 in critical uses), keeping the LLM for drafting.
- **Platform fit.** pgvector inside the customer's PostgreSQL, to fit AmpleLogic's .NET and
  PostgreSQL stack, with role-based retrieval filtering.
- **Monitoring.** Drift monitoring on reviewer edit and rejection rates, from the audit trail.
- **More uses of the retrieval layer.** SOP change-impact analysis and LMS question generation.

## Repository layout

```
app/        configuration, chunking, indexing, retrieval, Q&A and verifier (qa), deviation drafting
            (copilot), history search (deviations), guardrails, review and signing, audit trail, UI
data/       synthetic SOPs, public regulations, closed and new deviations (see data/README.md)
docs/       offline check report and log, screenshots
eval/       acceptance criteria, frozen golden sets and hashes, calibration results, CHANGELOG.md
scripts/    environment, Ollama start-up, index build, calibration, evaluations, golden-set checks,
            bill of materials (make_bom.py), offline verification (offline_check.sh)
bom.json    bill of materials: models, packages, licences and hashes
tests/      81 unit tests: verifier, citations, guardrails, audit chain, review signing
```
