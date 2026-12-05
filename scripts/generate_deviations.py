"""Generate the frozen SYNTHETIC historical deviation set (data/deviations/history.jsonl).

Deterministic (fixed seed): re-running produces byte-identical output, and the SHA-256
of the file is written to data/deviations/MANIFEST.json so any later change is detectable.

Design:
- 18 records belong to six planted recurrence patterns (e.g. punch wear on press C-02),
  so similar-case retrieval has real signal to find.
- 82 records are one-off events drawn from a scenario pool, including deliberate
  distractors (same symptom, different cause/equipment) so retrieval can't win on keywords.
- Each record carries an `_eval` block (pattern + scenario) used only for scoring.
  The indexer must exclude every field starting with "_".

Run:  python -m scripts.generate_deviations
"""

from __future__ import annotations

import hashlib
import json
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 20261204
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "deviations"

PRODUCTS = {
    "PCM-500": "Paracetamol 500 mg tablets",
    "MET-500": "Metformin HCl 500 mg film-coated tablets",
    "AML-5": "Amlodipine 5 mg tablets",
    "IBU-400": "Ibuprofen 400 mg film-coated tablets",
    "CTZ-10": "Cetirizine 10 mg film-coated tablets",
}
COATED = ["MET-500", "IBU-400", "CTZ-10"]

# ---------------------------------------------------------------------------
# Planted recurrence patterns (fixed dates, escalating CAPAs)
# ---------------------------------------------------------------------------
PATTERNS = [
    {
        "pattern": "P_PUNCH_C02",
        "dates": ["2025-11-18", "2026-02-24", "2026-05-27", "2026-08-19"],
        "area": "Compression Room 2", "equipment": "C-02", "products": ["PCM-500", "MET-500"],
        "category_6m": "Machine", "linked_sop": [("SOP-PRD-012", "6.2"), ("SOP-PRD-012", "6.4")],
        "titles": [
            "Individual weight variation out of limit on press C-02",
            "Weight variation and capping observed during compression on C-02",
            "Two consecutive IPC failures for tablet weight on C-02",
            "Tablet weight variation beyond ±5% on rotary press C-02",
        ],
        "descriptions": [
            "During the {t} IPC check, 3 of 20 tablets were outside the ±5% individual weight limit (lowest {lo} mg vs target {tg} mg). The press was stopped and adjusted; the next check also failed.",
            "Operator observed weight drift and occasional capping on C-02 at {t}. Two consecutive IPC checks showed individual weights outside ±5% of target {tg} mg. Upper punch station 14 showed visible tip wear at post-batch inspection.",
            "IPC at {t} showed individual tablet weights from {lo} mg to {hi} mg against a target of {tg} mg. Re-check after fill-depth adjustment failed again. Tablets since the last passing check were segregated.",
            "Weight variation outside limits on C-02 at {t}; capping on approximately 1% of tablets. Post-batch tooling inspection found worn lower punch tips on stations 6 and 14.",
        ],
        "immediate_action": "Press stopped; tablets produced since the last passing IPC check segregated and labelled ON HOLD; IPQA and QA informed.",
        "root_causes": [
            "Punch tip wear on upper punch station 14 not detected at pre-batch inspection; tooling at 92% of rated life.",
            "Worn punch tips (stations 6 and 14) caused inconsistent fill and compression; visual inspection under magnification was performed but wear acceptance criteria were not quantified.",
            "Recurrence of punch tip wear on C-02. Same tooling set PT-C02-07 reached rated life earlier than predicted because of the abrasive PCM-500 granule.",
            "Punch tip wear on C-02 tooling set PT-C02-07; replacement planning based on 80% life flag was not triggered because compression counts were entered late in the tooling logbook.",
        ],
        "severity": ["Major", "Major", "Major", "Major"],
        "capas": [
            [("corrective", "Replace punch set on stations 14."), ("preventive", "Retrain operators on punch inspection per SOP-PRD-012 section 6.2.")],
            [("corrective", "Replace punches on stations 6 and 14."), ("preventive", "Add quantitative tip-wear limits (gauge measurement) to the tooling specification.")],
            [("corrective", "Replace tooling set PT-C02-07."), ("preventive", "Reduce rated life for PCM-500 tooling by 20% based on wear data.")],
            [("corrective", "Replace tooling set PT-C02-07."), ("preventive", "Implement electronic compression counter feed into the tooling log to trigger the 80% life flag automatically.")],
        ],
    },
    {
        "pattern": "P_RH_DH02",
        "dates": ["2025-07-14", "2026-06-23", "2026-07-16", "2026-08-05"],
        "area": "Compression Room 2", "equipment": "DH-02", "products": ["MET-500", "PCM-500", "AML-5"],
        "category_6m": "Mother Nature", "linked_sop": [("SOP-PRD-012", "6.5"), ("SOP-QC-030", "6.3")],
        "titles": [
            "Relative humidity above action limit in Compression Room 2",
            "RH excursion to {rh}% RH during compression",
            "EMS alarm: compression room RH above 50%",
            "RH action-limit excursion in Compression Room 2 during monsoon",
        ],
        "descriptions": [
            "EMS recorded RH of {rh}% in Compression Room 2 from {t} for about 2 hours while batch {batch} was being compressed. Compression was stopped and the hopper covered.",
            "RH in Compression Room 2 rose to {rh}% at {t}. Sticking was observed on the upper punch faces. Dehumidifier DH-02 was found running with low reactivation temperature.",
            "EMS alarm at {t}: RH {rh}% in Compression Room 2 (action limit 50%). Outside ambient humidity was very high due to monsoon rain. DH-02 desiccant wheel was not rotating.",
            "During compression of batch {batch}, RH reached {rh}% at {t}. Engineering found the DH-02 reactivation heater tripped.",
        ],
        "immediate_action": "Compression stopped, hopper covered, Engineering called; exposed tablets and blend held for QA assessment (LOD and hardness re-tested).",
        "root_causes": [
            "Dehumidifier DH-02 reactivation heater failure during high ambient humidity.",
            "Reduced dehumidifier capacity: DH-02 reactivation heater element degraded; monsoon ambient load exceeded remaining capacity.",
            "DH-02 desiccant wheel drive belt broke; failure not detected because the unit has no rotation alarm.",
            "Repeat failure of DH-02 reactivation heater (same component as June/July 2026); monthly PM checks heater current but not outlet temperature.",
        ],
        "severity": ["Major", "Major", "Major", "Major"],
        "capas": [
            [("corrective", "Replace DH-02 reactivation heater.")],
            [("corrective", "Replace heater element."), ("preventive", "Increase DH-02 PM to monthly.")],
            [("corrective", "Replace drive belt."), ("preventive", "Install a wheel-rotation alarm on DH-02 linked to the EMS.")],
            [("corrective", "Replace heater and controller."), ("preventive", "Add reactivation outlet temperature check to monthly PM; evaluate a standby dehumidifier for the monsoon season.")],
        ],
    },
    {
        "pattern": "P_BAL07",
        "dates": ["2026-01-12", "2026-04-08", "2026-07-21"],
        "area": "Dispensing Booth DB-02", "equipment": "BAL-07", "products": ["AML-5", "CTZ-10", "IBU-400"],
        "category_6m": "Man", "linked_sop": [("SOP-PRD-010", "6.2"), ("SOP-ENG-021", "6.1")],
        "titles": [
            "Daily verification of balance BAL-07 not performed before use",
            "Balance BAL-07 used on night shift without daily verification entry",
            "Missing daily verification record for BAL-07",
        ],
        "descriptions": [
            "During BMR review it was found that BAL-07 was used at {t} for dispensing of batch {batch} without a daily verification entry in the balance logbook.",
            "IPQA found no daily three-point verification of BAL-07 for the night shift; the balance had been used to dispense excipients for batch {batch} at {t}.",
            "Logbook review showed BAL-07 was used at {t} (night shift) before the daily verification was recorded. The verification was performed only at 08:10 the next morning and passed.",
        ],
        "immediate_action": "Balance verified immediately (passed); dispensed quantities of the affected batch re-checked on a verified balance.",
        "root_causes": [
            "Night-shift operator overlooked the daily verification step (human error).",
            "Recurring missed verification on night shift; the night-shift dispensing checklist does not include balance verification and the shift starts at 22:00, after the logbook's 'daily' check is usually done.",
            "Third occurrence. System cause: the balance can be used without verification; no interlock exists and the logbook check depends on memory.",
        ],
        "severity": ["Minor", "Major", "Major"],
        "capas": [
            [("corrective", "Retrain night-shift operator on SOP-PRD-010 section 6.2.")],
            [("corrective", "Add balance verification to the night-shift checklist."), ("preventive", "Retrain all dispensing staff.")],
            [("corrective", "Configure BAL-07 software to block weighing until the daily verification is recorded (electronic interlock)."), ("preventive", "Extend the interlock to all dispensing balances.")],
        ],
    },
    {
        "pattern": "P_HOLD_BREAKDOWN",
        "dates": ["2025-09-09", "2026-03-17", "2026-09-29"],
        "area": "Granulation Suite 1", "equipment": "BL-01", "products": ["PCM-500", "AML-5", "MET-500"],
        "category_6m": "Method", "linked_sop": [("SOP-PRD-011", "6.4"), ("SOP-ENG-021", "6.6")],
        "titles": [
            "Lubricated blend hold time exceeded before compression",
            "Hold time of lubricated blend exceeded due to compression delay",
            "Blend hold time exceeded after press breakdown",
        ],
        "descriptions": [
            "Lubricated blend of batch {batch} (lubrication completed {t}) was compressed 80 hours after lubrication because press C-01 was under breakdown maintenance.",
            "Compression of batch {batch} started 55 hours after end of lubrication; the scheduled press C-03 had a main motor fault and the batch was not re-planned.",
            "Batch {batch} lubricated blend held for 61 hours before compression due to breakdown of C-02 turret drive; hold expiry was not checked at shift handover.",
        ],
        "immediate_action": "Blend labelled ON HOLD; QA impact assessment with additional assay, dissolution and LOD testing before use.",
        "root_causes": [
            "Unplanned press breakdown; no procedure to re-plan downstream compression when a press is down.",
            "Press breakdown combined with production planning that does not check blend hold expiry when re-scheduling.",
            "Hold expiry date/time on the container label was not reviewed at shift handover; planning system does not flag approaching hold expiry.",
        ],
        "severity": ["Major", "Major", "Major"],
        "capas": [
            [("corrective", "Assess and release blend after additional testing."), ("preventive", "Add breakdown re-planning step to production planning procedure.")],
            [("corrective", "Re-plan affected batches."), ("preventive", "Planning to check hold expiry before re-scheduling (checklist).")],
            [("corrective", "Assess blend."), ("preventive", "Configure eBMR to alarm 8 hours before blend hold expiry.")],
        ],
    },
    {
        "pattern": "P_HPLC05_AUDIT",
        "dates": ["2026-02-03", "2026-06-10"],
        "area": "QC Laboratory", "equipment": "HPLC-05", "products": ["MET-500", "IBU-400"],
        "category_6m": "Man", "linked_sop": [("SOP-QA-040", "6.3"), ("SOP-QC-004", "6.2")],
        "titles": [
            "Assay result released without CDS audit trail review (HPLC-05)",
            "CDS audit trail review not documented before result approval on HPLC-05",
        ],
        "descriptions": [
            "QA self-inspection found that the assay result of batch {batch} acquired on HPLC-05 on {when} was approved without the reviewer's CDS audit trail review record.",
            "During release review of batch {batch}, the CDS audit trail review checkbox for the HPLC-05 sequence of {when} was blank; the audit trail showed two manual re-integrations.",
        ],
        "immediate_action": "Audit trail reviewed retrospectively; re-integrations assessed as justified; batch release placed on hold until review complete.",
        "root_causes": [
            "Reviewer under time pressure skipped the audit trail review step; CDS allows approval without it.",
            "Recurrence: CDS workflow still permits result approval without the audit trail review step being completed.",
        ],
        "severity": ["Major", "Major"],
        "capas": [
            [("corrective", "Retrain reviewers on SOP-QA-040 section 6.3.")],
            [("corrective", "Configure CDS to require the audit trail review e-signature before result approval."), ("preventive", "Check the same configuration in LIMS.")],
        ],
    },
    {
        "pattern": "P_COATING_PICKING",
        "dates": ["2026-04-22", "2026-10-07"],
        "area": "Coating Room", "equipment": "CP-01", "products": ["IBU-400", "MET-500"],
        "category_6m": "Method", "linked_sop": [("SOP-PRD-013", "6.2"), ("SOP-PRD-013", "6.4")],
        "titles": [
            "Picking and sticking on film-coated tablets in CP-01",
            "Tablet picking and twinning during film coating",
        ],
        "descriptions": [
            "During coating of batch {batch} at {t}, picking was observed on about 2% of tablets. Bed temperature had dropped to 37 °C while spray rate was at the upper end of the range.",
            "Picking and twinning observed on tablets of batch {batch} at {t}; exhaust temperature 38 °C, spray rate increased by the operator to recover time lost to a gun blockage.",
        ],
        "immediate_action": "Spray stopped, tablets dried in the pan, defective tablets sorted; batch held for QA decision.",
        "root_causes": [
            "Spray rate too high for the bed temperature; operator increased spray rate to compensate for slow weight gain.",
            "Recurrence: spray rate increased beyond batch-record value after a gun blockage; batch record allows a wide spray range without a bed-temperature interlock.",
        ],
        "severity": ["Minor", "Major"],
        "capas": [
            [("corrective", "Sort tablets; retrain coating operators.")],
            [("corrective", "Narrow spray rate range in batch record."), ("preventive", "Add a bed-temperature-low alarm that pauses spraying.")],
        ],
    },
]

# ---------------------------------------------------------------------------
# One-off scenario pool (includes distractors)
# ---------------------------------------------------------------------------
SCENARIOS = [
    dict(key="S_WEIGHT_FLOW_C01", area="Compression Room 1", equipment=["C-01"], cat="Material", sev="Minor",
         sop=[("SOP-PRD-012", "6.4")], title="Tablet weight variation on C-01 due to poor granule flow",
         desc="IPC at {t} showed average weight at -3.4% of target on C-01 for batch {batch}. Hopper showed bridging; granules had a high fines content.",
         rc="High fines in the granules from over-milling caused poor flow and inconsistent die fill.",
         capa=[("corrective", "Adjust feed frame speed and re-sieve granules."), ("preventive", "Add fines limit to granule IPC.")]),
    dict(key="S_HARDNESS_LOW", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Minor",
         sop=[("SOP-PRD-012", "6.3"), ("SOP-PRD-012", "6.4")], title="Tablet hardness below limit",
         desc="Hardness of 10 tablets at {t} ranged 6.5–7.8 kP (limit 8–12 kP) on {eq} for batch {batch}. Main compression force was below the batch-record setting.",
         rc="Compression force set point entered incorrectly after changeover.",
         capa=[("corrective", "Correct force set point; second-person verification of set points after changeover.")]),
    dict(key="S_FRIABILITY", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Major",
         sop=[("SOP-PRD-012", "6.3")], title="Friability above 1.0% at end of batch",
         desc="Friability at end of batch {batch} on {eq} was 1.4% (limit NMT 1.0%). Granule LOD at compression was 1.2% (below 1.5% limit), suggesting over-dried granules.",
         rc="Over-drying in FBD; LOD sampled from top of bed only.",
         capa=[("corrective", "Reprocess decision by QA."), ("preventive", "Sample LOD from three bed locations.")]),
    dict(key="S_LOD_HIGH", area="Granulation Suite {n}", equipment=["FBD-01", "FBD-02"], cat="Method", sev="Minor",
         sop=[("SOP-PRD-011", "6.2")], title="LOD above limit after drying",
         desc="LOD of granules of batch {batch} in {eq} was 3.1% at the end of planned drying (limit 1.5–2.5%).",
         rc="Wet mass heavier than usual because binder addition ran long; drying extended per SOP.",
         capa=[("corrective", "Continue drying in 10-minute steps until LOD within limit (done).")]),
    dict(key="S_FBD_BAG", area="Granulation Suite {n}", equipment=["FBD-01", "FBD-02"], cat="Machine", sev="Major",
         sop=[("SOP-ENG-021", "6.4")], title="Torn filter bag found in fluid bed dryer",
         desc="At the end of drying of batch {batch}, a 3 cm tear was found in the {eq} filter bag. Fine powder was visible in the exhaust duct.",
         rc="Filter bag used beyond its replacement interval; monthly inspection missed due to production pressure.",
         capa=[("corrective", "Replace bag; assess batch yield and fines."), ("preventive", "Track filter bag usage hours.")]),
    dict(key="S_OVERLUBE", area="Granulation Suite 1", equipment=["BL-01"], cat="Method", sev="Major",
         sop=[("SOP-PRD-011", "6.3")], title="Lubrication blending time exceeded",
         desc="Lubrication blending of batch {batch} in BL-01 ran for 9 minutes against 3 minutes in the BMR; the blender timer was not reset after a stop.",
         rc="Blender timer does not reset automatically after an interrupted cycle.",
         capa=[("corrective", "Assess dissolution of the batch."), ("preventive", "Engineering to configure automatic timer reset.")]),
    dict(key="S_DISP_TOL", area="Dispensing Booth DB-0{n}", equipment=["BAL-03", "BAL-05"], cat="Man", sev="Major",
         sop=[("SOP-PRD-010", "6.3")], title="Dispensed excipient outside tolerance",
         desc="Dispensed microcrystalline cellulose for batch {batch} was 1.8% above target (tolerance ±1.0%), detected by the checker at {t}.",
         rc="Operator read gross instead of net weight; container tare not re-zeroed.",
         capa=[("corrective", "Re-dispense."), ("preventive", "Balance printout with tare/net mandatory.")]),
    dict(key="S_WRONG_LOT", area="Dispensing Booth DB-0{n}", equipment=["BAL-03", "BAL-05"], cat="Material", sev="Critical",
         sop=[("SOP-PRD-010", "6.3"), ("SOP-QA-001", "6.3")], title="Wrong lot of excipient dispensed and charged",
         desc="During BMR review it was found that lactose lot L-{lot} (status QUARANTINE) was dispensed and charged into batch {batch} instead of the approved lot.",
         rc="Quarantine and approved lots stored on the same pallet location; status label overlooked by both operator and checker.",
         capa=[("corrective", "Reject batch."), ("preventive", "Warehouse system to block issue of quarantine lots (barcode scan).")]),
    dict(key="S_LINE_CLEARANCE", area="Dispensing Booth DB-0{n}", equipment=["DB-01", "DB-02"], cat="Man", sev="Minor",
         sop=[("SOP-PRD-010", "6.1")], title="Line clearance not signed by second person",
         desc="Line clearance for dispensing of batch {batch} at {t} was signed by the operator only; the second-person signature was missing.",
         rc="Second person called away; operator proceeded.",
         capa=[("corrective", "Retrain; supervisor review of line-clearance records.")]),
    dict(key="S_DIRTY_HOLD", area="Granulation Suite {n}", equipment=["RMG-01", "RMG-02"], cat="Method", sev="Minor",
         sop=[("SOP-ENG-020", "6.2")], title="Dirty equipment hold time exceeded",
         desc="{eq} was cleaned 31 hours after end of use of batch {batch} (limit 24 hours) because of a cleaning-crew shortage on Sunday.",
         rc="Weekend cleaning not resourced.",
         capa=[("corrective", "Perform Type A cleaning with swab."), ("preventive", "Weekend cleaning roster.")]),
    dict(key="S_CLEAN_HOLD", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Major",
         sop=[("SOP-ENG-020", "6.3")], title="Equipment used after clean hold time expired",
         desc="{eq} was used for batch {batch} 84 hours after cleaning (clean hold limit 72 hours). Status label expiry not checked.",
         rc="Pre-start check did not include clean-hold expiry verification.",
         capa=[("corrective", "Assess batch; re-clean."), ("preventive", "Add clean-hold expiry to pre-start checklist.")]),
    dict(key="S_RESIDUE", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Major",
         sop=[("SOP-ENG-020", "6.4"), ("SOP-ENG-020", "6.5")], title="Visible residue found after Type A cleaning",
         desc="IPQA found white powder residue in the feed frame of {eq} after Type A cleaning at {t} for product changeover.",
         rc="Feed frame not fully dismantled; cleaning instruction lacked a dismantling diagram.",
         capa=[("corrective", "Re-clean and swab."), ("preventive", "Add pictorial dismantling instruction.")]),
    dict(key="S_DP_LOW", area="Granulation Suite {n}", equipment=["AHU-02", "AHU-03"], cat="Mother Nature", sev="Major",
         sop=[("SOP-QC-030", "6.2"), ("SOP-QC-030", "6.3")], title="Differential pressure below minimum",
         desc="EMS showed differential pressure of 6 Pa between the granulation room and corridor for 40 minutes at {t} (minimum 10 Pa).",
         rc="Door interlock failure kept airlock doors open.",
         capa=[("corrective", "Repair interlock."), ("preventive", "Door-open alarm.")]),
    dict(key="S_TEMP_HIGH", area="Coating Room", equipment=["AHU-05"], cat="Mother Nature", sev="Major",
         sop=[("SOP-QC-030", "6.2")], title="Room temperature above action limit",
         desc="Coating Room temperature reached 26.5 °C at {t} for 90 minutes (action limit 25 °C). Chilled water supply to AHU-05 was interrupted.",
         rc="Chilled water pump trip.",
         capa=[("corrective", "Repair pump."), ("preventive", "Standby pump auto-changeover.")]),
    dict(key="S_RH_COATING", area="Coating Room", equipment=["AHU-05"], cat="Mother Nature", sev="Minor",
         sop=[("SOP-QC-030", "6.3")], title="Alert-level RH in Coating Room",
         desc="RH in the Coating Room reached 47% (alert 45%, action 50%) at {t}; no product exposed.",
         rc="AHU-05 cooling coil fouling.",
         capa=[("corrective", "Clean coil.")]),
    dict(key="S_CAL_OVERDUE", area="Compression Room {n}", equipment=["HT-02", "HT-03"], cat="Measurement", sev="Major",
         sop=[("SOP-ENG-021", "6.2"), ("SOP-ENG-021", "6.3")], title="Hardness tester used with overdue calibration",
         desc="Hardness tester {eq} was used for IPC of batch {batch} on {when}; its calibration had been due 6 days earlier.",
         rc="Calibration schedule reminder sent to a former employee's mailbox.",
         capa=[("corrective", "Calibrate; impact assessment (as-found within tolerance)."), ("preventive", "Role-based reminder distribution.")]),
    dict(key="S_PM_OVERDUE", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Major",
         sop=[("SOP-ENG-021", "6.5")], title="Preventive maintenance overdue for tablet press",
         desc="Quarterly PM of {eq} was overdue by 22 days without approved postponement while batch {batch} was compressed.",
         rc="PM postponed informally due to production schedule; no formal approval sought.",
         capa=[("corrective", "Perform PM."), ("preventive", "PM due list reviewed in weekly planning meeting.")]),
    dict(key="S_SUSP_EXPIRED", area="Coating Room", equipment=["CP-01"], cat="Method", sev="Major",
         sop=[("SOP-PRD-013", "6.1")], title="Coating suspension used beyond 24 hours",
         desc="Coating suspension for batch {batch} prepared at {t} was used for 29 hours after preparation (limit 24 hours) because coating was interrupted.",
         rc="Suspension expiry not labelled on the vessel.",
         capa=[("corrective", "Assess batch appearance and dissolution."), ("preventive", "Expiry time label on suspension vessel.")]),
    dict(key="S_COLOUR_VAR", area="Coating Room", equipment=["CP-01"], cat="Machine", sev="Minor",
         sop=[("SOP-PRD-013", "6.4")], title="Colour variation on film-coated tablets",
         desc="Mottled colour observed on tablets of batch {batch} at {t}; spray gun 2 was partially blocked.",
         rc="Partially blocked spray gun nozzle; suspension not sieved before use.",
         capa=[("corrective", "Clean gun; sort tablets."), ("preventive", "Sieve suspension through 100 mesh.")]),
    dict(key="S_OOS_ASSAY", area="QC Laboratory", equipment=["HPLC-02", "HPLC-03"], cat="Material", sev="Major",
         sop=[("SOP-QC-004", "6.4"), ("SOP-QA-001", "6.4")], title="Confirmed OOS for assay",
         desc="Assay of batch {batch} was 93.2% (limit 95.0–105.0%). Phase I found no laboratory error on {eq}; OOS confirmed and Phase II opened.",
         rc="API potency at lower end; dispensing not potency-adjusted.",
         capa=[("corrective", "Reject batch."), ("preventive", "Potency-adjusted dispensing for API.")]),
    dict(key="S_SHARED_LOGIN", area="QC Laboratory", equipment=["LIMS"], cat="Man", sev="Major",
         sop=[("SOP-QA-040", "6.2")], title="Shared LIMS log-in used for result entry",
         desc="Audit trail review showed results for batch {batch} entered under analyst A's user ID at {t} while analyst A was on leave.",
         rc="Analyst B used analyst A's open session; session timeout set to 4 hours.",
         capa=[("corrective", "Investigate data; re-verify results."), ("preventive", "Session timeout 10 minutes; disciplinary process.")]),
    dict(key="S_DAMAGED_CONTAINER", area="Warehouse", equipment=["WH-RCV"], cat="Material", sev="Minor",
         sop=[("SOP-PRD-010", "6.3")], title="Damaged raw material container received",
         desc="Two drums of starch lot L-{lot} were received with torn outer bags at {t}; inner liners intact.",
         rc="Transport damage.",
         capa=[("corrective", "Quarantine and sample damaged drums separately; inform supplier.")]),
    dict(key="S_FOREIGN_PARTICLE", area="Granulation Suite {n}", equipment=["RMG-01", "RMG-02"], cat="Machine", sev="Critical",
         sop=[("SOP-QA-001", "6.3"), ("SOP-QA-001", "6.6")], title="Foreign particle found in granules",
         desc="A black particle (~2 mm) was found in granules of batch {batch} during sieving at {t}. FTIR indicated a gasket material.",
         rc="Degraded {eq} lid gasket.",
         capa=[("corrective", "Reject/rework decision; replace gasket."), ("preventive", "Add gasket inspection to PM.")]),
    dict(key="S_BMR_SIGNATURE", area="Compression Room {n}", equipment=["eBMR"], cat="Man", sev="Minor",
         sop=[("SOP-QA-040", "6.1")], title="BMR entry not signed contemporaneously",
         desc="IPC entry at {t} for batch {batch} was recorded but not signed until the end of shift.",
         rc="Operator batch-signed entries at end of shift.",
         capa=[("corrective", "Retrain on contemporaneous recording.")]),
    dict(key="S_DISSOLUTION_OOT", area="QC Laboratory", equipment=["DISSO-01"], cat="Method", sev="Minor",
         sop=[("SOP-QC-004", "6.5")], title="Out-of-trend dissolution result",
         desc="Dissolution of batch {batch} was 86% at 30 minutes (spec NLT 80%) versus a trend of 92–95%.",
         rc="Batch compressed at upper hardness range.",
         capa=[("corrective", "Trend review; no batch impact.")]),
    dict(key="S_CHANGE_NOT_APPROVED", area="Compression Room {n}", equipment=["C-01", "C-03"], cat="Method", sev="Major",
         sop=[("SOP-QA-003", "6.2")], title="Change implemented before change control approval",
         desc="New feed frame paddles were installed on {eq} on {when} before the change request was approved by QA.",
         rc="Engineering assumed like-for-like; part had a different design.",
         capa=[("corrective", "Retrospective change control and qualification."), ("preventive", "Spare-part master list flags non-identical parts.")]),
]


def fmt_batch(rng: random.Random, prod: str, d: date) -> str:
    return f"{prod}-{d.strftime('%y')}{rng.randint(100, 999)}"


def time_str(rng: random.Random) -> str:
    return f"{rng.randint(0, 23):02d}:{rng.choice(['00', '15', '30', '45'])}"


def build() -> list[dict]:
    rng = random.Random(SEED)
    records: list[dict] = []

    for p in PATTERNS:
        for i, ds in enumerate(p["dates"]):
            d = date.fromisoformat(ds)
            prod = p["products"][i % len(p["products"])]
            batch = fmt_batch(rng, prod, d)
            tg = 600 if prod == "PCM-500" else 550
            t = time_str(rng)
            subs = dict(t=t, when=f"{ds} {t}", batch=batch, tg=tg, lo=tg - rng.randint(32, 45), hi=tg + rng.randint(31, 40), rh=rng.choice([53, 54, 56, 58]))
            records.append(dict(
                date_occurred=ds, area=p["area"], equipment_id=p["equipment"], product_code=prod,
                product=PRODUCTS[prod], batch_no=batch,
                title=p["titles"][i].format(**subs), description=p["descriptions"][i].format(**subs),
                immediate_action=p["immediate_action"], category_6m=p["category_6m"],
                root_cause=p["root_causes"][i], severity=p["severity"][i],
                capa=[{"type": t, "action": a} for t, a in p["capas"][i]],
                linked_sop=[{"doc_id": d_, "section": s} for d_, s in p["linked_sop"]],
                _eval={"pattern": p["pattern"], "scenario": p["pattern"]},
            ))

    start, end = date(2025, 1, 6), date(2026, 10, 30)
    span = (end - start).days
    # Critical events happen at most once; other one-offs at most 4 times (each repeat is linked
    # as a recurrence below, consistent with SOP-QA-001 section 6.6).
    used: dict[str, int] = {}
    for _ in range(100 - len(records)):
        s = rng.choice([x for x in SCENARIOS if used.get(x["key"], 0) < (1 if x["sev"] == "Critical" else 4)])
        used[s["key"]] = used.get(s["key"], 0) + 1
        d = start + timedelta(days=rng.randint(0, span))
        eq = rng.choice(s["equipment"])
        prod = rng.choice(COATED if s["area"] == "Coating Room" else list(PRODUCTS))
        batch = fmt_batch(rng, prod, d)
        n = rng.choice([1, 2]) if "DB-0" in s["area"] or "Suite" in s["area"] else rng.choice([1, 3])
        t = time_str(rng)
        subs = dict(t=t, when=f"{d.isoformat()} {t}", batch=batch, eq=eq, lot=rng.randint(10000, 99999), n=n)
        records.append(dict(
            date_occurred=d.isoformat(), area=s["area"].format(**subs), equipment_id=eq, product_code=prod,
            product=PRODUCTS[prod], batch_no=batch, title=s["title"], description=s["desc"].format(**subs),
            immediate_action="Affected material segregated and labelled ON HOLD; supervisor and QA informed.",
            category_6m=s["cat"], root_cause=s["rc"].format(**subs), severity=s["sev"],
            capa=[{"type": t, "action": a} for t, a in s["capa"]],
            linked_sop=[{"doc_id": d_, "section": sec} for d_, sec in s["sop"]],
            _eval={"pattern": None, "scenario": s["key"]},
        ))

    records.sort(key=lambda r: (r["date_occurred"], r["title"]))
    for i, r in enumerate(records, start=1):
        r["id"] = f"DEV-{r['date_occurred'][:4]}-{i:03d}"

    # Link each record to the previous one of the same pattern/scenario, and apply
    # SOP-QA-001 section 6.6: same root cause again within 12 months -> at least Major.
    last: dict[str, dict] = {}
    for r in records:
        key = r["_eval"]["scenario"]
        prev = last.get(key)
        r["recurrence_of"] = prev["id"] if prev else None
        d = date.fromisoformat(r["date_occurred"])
        if prev and r["severity"] == "Minor" and (d - date.fromisoformat(prev["date_occurred"])).days <= 365:
            r["severity"] = "Major"
            r["root_cause"] += f" Recurrence of {prev['id']} within 12 months; classified Major per SOP-QA-001 section 6.6."
        last[key] = r

    for r in records:
        d = date.fromisoformat(r["date_occurred"])
        days = {"Minor": 12, "Major": 26, "Critical": 28}[r["severity"]]
        r["closure_date"] = (d + timedelta(days=days)).isoformat()
        r["status"] = "Closed"
        r["synthetic"] = True

    order = ["id", "date_occurred", "closure_date", "status", "area", "equipment_id", "product_code", "product",
             "batch_no", "title", "description", "immediate_action", "category_6m", "root_cause", "severity",
             "capa", "linked_sop", "recurrence_of", "synthetic", "_eval"]
    return [{k: r[k] for k in order} for r in records]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    recs = build()
    path = OUT / "history.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs), encoding="utf-8")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT / "MANIFEST.json").write_text(json.dumps({
        "file": "history.jsonl", "records": len(recs), "seed": SEED, "sha256": sha,
        "generator": "scripts/generate_deviations.py", "note": "SYNTHETIC - no client data. Fields starting with '_' are for evaluation only and must not be indexed.",
    }, indent=2) + "\n", encoding="utf-8")
    from collections import Counter
    print(f"{len(recs)} records -> {path}\nsha256 {sha}")
    print("severity:", dict(Counter(r["severity"] for r in recs)))
    print("6M:", dict(Counter(r["category_6m"] for r in recs)))
    print("patterns:", dict(Counter(r["_eval"]["pattern"] for r in recs if r["_eval"]["pattern"])))
