---
doc_id: SOP-QA-040
title: Data Integrity and Audit Trail Review
doc_type: SOP
version: 2
status: Effective
effective_date: 2025-09-01
supersedes: 1
site: Meridian Oral Solids Plant (SYNTHETIC - no client data)
---

# SOP-QA-040 Data Integrity and Audit Trail Review

## 1. Purpose

To define the site's data integrity expectations and the review of audit trails in GMP computerised systems.

## 2. Scope

Paper and electronic GMP records, including the eQMS, LIMS, chromatography data system (CDS), EMS, eBMR and any AI-assisted tools used for GMP documentation.

## 6. Procedure

### 6.1 ALCOA+ principles

All GMP data shall be Attributable, Legible, Contemporaneous, Original and Accurate, and also Complete, Consistent, Enduring and Available (ALCOA+).

### 6.2 Access control

6.2.1 Each user has a unique user ID. Shared or generic log-ins are prohibited for GMP activities.

6.2.2 Passwords expire every 90 days. Accounts are locked after five (5) failed log-in attempts.

6.2.3 User access rights are reviewed every six (6) months by the system owner and QA.

### 6.3 Audit trails

6.3.1 Audit trails shall be enabled in all GMP computerised systems and shall not be editable or disabled by users.

6.3.2 Audit trail review frequency:

| System | Review |
|---|---|
| Chromatography data system (CDS) | Before release of every result (by the reviewer) |
| LIMS and eBMR | Per batch, before batch release |
| EMS | Monthly |
| eQMS and AI-assisted drafting tools | Quarterly, and for each record selected in self-inspection |

6.3.3 Any deletion, re-integration or modification of GMP data must carry a documented reason. Unexplained changes are a deviation under SOP-QA-001 and are classified at least Major.

### 6.4 Records generated with AI assistance

For any GMP record drafted with an AI-assisted tool, the system shall retain: the user, date and time, the model name and version, the prompt template version, the source documents and sections retrieved, the tool's original output, and the reviewer's final approved version with electronic signature.

## 7. References

- 21 CFR Part 11; 21 CFR 211.68, 211.180, 211.194
- EU GMP Annex 11 sections 9 and 12
- MHRA GxP Data Integrity Guidance (2018); WHO TRS 1033 Annex 4

## 8. Revision history

| Version | Effective | Change |
|---|---|---|
| 1 | 2023-02-01 | First issue |
| 2 | 2025-09-01 | Added section 6.4 on AI-assisted records |
