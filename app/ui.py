"""Streamlit front end. Run:  streamlit run app/ui.py   (binds to 127.0.0.1, no telemetry)."""

from __future__ import annotations

import json
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # `streamlit run app/ui.py` from the root

import streamlit as st  # noqa: E402

from app import config, index, model_manager  # noqa: E402
from app.audit import AuditLog  # noqa: E402
from app.copilot import PROMPT_VERSION as DEV_PROMPT, investigate, to_markdown  # noqa: E402
from app.deviations import governing_retriever, history_retriever, load_all_new_cases, record_text  # noqa: E402
from app.qa import PROMPT_VERSION as QA_PROMPT, answer_question  # noqa: E402
from app.retrieve import Retriever  # noqa: E402
from app.review import MEANINGS, sign_review  # noqa: E402

st.set_page_config(page_title="Deviation Co-pilot (offline)", layout="wide")


@st.cache_resource
def sop_retriever() -> Retriever:
    return Retriever()


@st.cache_resource
def gov_retriever() -> Retriever:
    return governing_retriever()


@st.cache_resource
def hist_retriever() -> Retriever:
    return history_retriever()


def audit() -> AuditLog:
    return AuditLog(config.AUDIT_DB)


def cite_line(c) -> str:
    mark = "✅" if c.valid else "❌"
    moved = f" _(cited as {c.source}, found here)_" if c.reattributed else ""
    return f"{mark} **{c.label or c.source}**{moved}: “{c.quote}”"


# ---------- sidebar ----------
with st.sidebar:
    st.markdown("### Deviation Co-pilot")
    st.caption("Runs entirely on this laptop. Synthetic plant data, no client data.")
    model = st.selectbox("Generator model", [config.LLM_MODEL, config.LLM_FALLBACK_MODEL])
    st.markdown("**The tool proposes. A person decides. The record shows who.**")
    st.caption("It never classifies, approves, closes or releases (SOP-QA-001 6.8.4).")

tab_dev, tab_qa, tab_audit, tab_sys = st.tabs(["Deviation co-pilot", "SOP Q&A", "Audit trail", "System check"])

# ---------- deviation co-pilot ----------
with tab_dev:
    cases = {c["id"]: c for c in load_all_new_cases()}
    case_id = st.selectbox("New deviation", list(cases), format_func=lambda i: f"{i}: {cases[i]['title']}")
    case = cases[case_id]
    with st.expander("Deviation record (C0)", expanded=True):
        st.text(record_text(case))

    if st.button("Draft investigation", type="primary"):
        with st.spinner("Searching SOPs and past deviations, then drafting (one model at a time)..."):
            st.session_state["draft"] = investigate(case, gov_retriever(), hist_retriever(), audit(), model=model)
    r = st.session_state.get("draft")
    if r is not None and r.case_id == case_id:
        ctx = r.context
        st.warning("AI-generated draft for the investigator. Every statement must be checked against the "
                   "sources before use (SOP-QA-001 6.8.2).")
        if ctx.injection_warning:
            st.error(f"The record contains instruction-like text (“{ctx.injection_warning}”). "
                     "It was treated as data, not as an instruction.")
        if r.status != "drafted":
            st.error("The model did not return a valid draft after one retry. Nothing is shown.")
        else:
            c1, c2, c3 = st.columns(3)
            c1.metric("Similar past deviations", len(ctx.similar))
            c2.metric("Recurrence (12 months)",
                      "Yes" if ctx.prior_in_window else ("Possible" if ctx.possible_in_window else "No"))
            c3.metric("Severity suggestion", r.severity_suggested)
            if r.severity_note:
                st.info(r.severity_note)
            if r.severity_precedent_note:
                st.warning(r.severity_precedent_note)

            st.subheader("Similar past deviations")
            if ctx.similar:
                st.dataframe([{"id": h.chunk.doc_id, "date": h.chunk.effective_date, "title": h.chunk.title,
                               "similarity": round(h.rerank, 3),
                               "within 12 months": h.chunk.doc_id in ctx.prior_in_window} for h in ctx.similar],
                             hide_index=True, width="stretch")
            elif ctx.possible:
                st.write("No closely similar past deviation found. Possible matches, for you to confirm or reject:")
                st.dataframe([{"id": h.chunk.doc_id, "date": h.chunk.effective_date, "title": h.chunk.title,
                               "similarity": round(h.rerank, 3),
                               "within 12 months": h.chunk.doc_id in ctx.possible_in_window} for h in ctx.possible],
                             hide_index=True, width="stretch")
                if ctx.possible_in_window:
                    st.warning(f"If you confirm {', '.join(ctx.possible_in_window)} as the same failure mode, "
                               "SOP-QA-001 6.6 makes this deviation at least Major and a CAPA mandatory. "
                               "The software has not raised the severity.")
            else:
                st.write("No closely similar past deviation found.")

            st.subheader("Summary")
            for c in r.summary:
                if c.supported:
                    st.markdown(f"- {c.statement}")
                    for x in c.citations:
                        st.caption(cite_line(x))

            st.subheader("Root-cause hypotheses (for the investigator)")
            for i, h in enumerate(r.hypotheses, 1):
                label = f"{i}. [{h.category_6m} · {h.confidence}] {h.hypothesis}"
                with st.expander(label + ("" if h.grounded else "  ⚠️ evidence not verified")):
                    for j, w in enumerate(h.why_chain, 1):
                        st.markdown(f"**Why {j}.** {w}")
                    for e in h.evidence:
                        st.caption(f"{'✅' if e['valid'] else '❌'} {e['label'] or e['source']}: “{e['quote']}”")

            if r.category_precedent_note:
                st.warning(r.category_precedent_note)

            st.subheader("CAPA ideas")
            for cp in r.capa_ideas:
                st.markdown(f"- **{cp.type}** (hypothesis {cp.addresses_hypothesis}): {cp.action}")
            for f in r.capa_flags:
                st.error(f)

            st.subheader("Governing SOP sections")
            linked = {h.chunk.chunk_id: h.extra["linked_by"] for h in ctx.sop_hits if h.extra.get("linked_by")}
            for c in (c for c in r.governing_sops if c.valid):
                st.caption(cite_line(c) + (f" · linked by QA in {', '.join(linked[c.chunk_id])}"
                                           if c.chunk_id in linked else ""))
            if r.no_specific_procedure:
                st.warning("No plant SOP section specific to this activity was found: possible procedure gap "
                           "for the investigator to assess.")
            regs = [c for c in r.applicable_regulations if c.valid]
            if regs:
                st.subheader("Applicable GMP regulations")
                for c in regs:
                    st.caption(cite_line(c))

            dropped = [c for c in r.summary + ([r.severity_rationale] if r.severity_rationale else []) if not c.supported]
            if dropped:
                with st.expander(f"Removed by verification ({len(dropped)})"):
                    for c in dropped:
                        st.markdown(f"- ~~{c.statement}~~ ({c.reason})")

            st.subheader("Review and sign")
            ai_text = to_markdown(r)
            with st.form("review"):
                final = st.text_area("Investigator's text (edit as needed)", ai_text, height=360)
                decision = st.radio("Decision", list(MEANINGS), format_func=lambda d: MEANINGS[d], horizontal=False)
                comment = st.text_input("Comment (optional)")
                u = st.text_input("User name")
                pw = st.text_input("Password (re-enter to sign)", type="password")
                if st.form_submit_button("Sign"):
                    try:
                        entry = sign_review(audit(), username=u, password=pw, case_id=r.case_id,
                                            draft_audit=r.audit, decision=decision, ai_text=ai_text,
                                            final_text=final, comment=comment)
                        st.success(f"Signed. Audit entry #{entry['seq']}, hash {entry['hash'][:16]}…")
                    except PermissionError as e:
                        st.error(str(e))
            st.caption(f"Draft audit entry #{r.audit['seq']} · prompt {DEV_PROMPT} · "
                       f"{ {k: round(v, 1) for k, v in r.timings.items()} } s")

# ---------- SOP Q&A ----------
with tab_qa:
    q = st.text_input("Ask about the SOPs or GMP regulations",
                      placeholder="What is the maximum hold time of the lubricated blend before compression?")
    if st.button("Ask") and q.strip():
        with st.spinner("Retrieving and answering..."):
            res = answer_question(q, sop_retriever(), audit(), model=model)
        if res.status.startswith("refused"):
            st.error(res.answer)
        elif res.status != "answered":
            st.info(res.answer)
        else:
            st.success(res.answer)
        for cl in res.claims:
            if cl.supported:
                for x in cl.citations:
                    st.caption(cite_line(x))
        removed = [cl for cl in res.claims if not cl.supported]
        if removed:
            with st.expander(f"Removed by verification ({len(removed)})"):
                for cl in removed:
                    st.markdown(f"- ~~{cl.statement}~~ ({cl.reason})")
        st.caption(f"status {res.status} · audit entry #{res.audit['seq']} · prompt {QA_PROMPT}")

# ---------- audit trail ----------
with tab_audit:
    log = audit()
    ok, bad = log.verify()
    (st.success if ok else st.error)(f"Hash chain intact: {ok}" + ("" if ok else f" (first broken entry #{bad})"))
    st.caption(f"Head hash: {log.head()}")
    st.dataframe([{"#": e["seq"], "time (UTC)": e["ts"], "user": e["actor"], "action": e["action"],
                   "hash": e["hash"][:16]} for e in log.entries(100)], hide_index=True, width="stretch")
    seq = st.number_input("Show entry #", min_value=1, step=1)
    match = [e for e in log.entries(10_000) if e["seq"] == seq]
    if match:
        st.json(match[0]["payload"], expanded=False)
    if st.button("Tamper demo (on a copy)"):
        tmp = Path(tempfile.mkdtemp()) / "audit_copy.db"
        shutil.copy(config.AUDIT_DB, tmp)
        con = sqlite3.connect(tmp)
        con.execute("DROP TRIGGER audit_no_update")
        con.execute("UPDATE audit_log SET payload = json_set(payload, '$.answer', 'edited') WHERE seq = 1")
        con.commit()
        con.close()
        ok2, bad2 = AuditLog(tmp).verify()
        st.write(f"Copy edited at entry #1 → chain intact: **{ok2}**, first broken entry: **#{bad2}**. "
                 "The original log is untouched.")

# ---------- system check ----------
with tab_sys:
    st.markdown("**Offline settings**")
    st.json({k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "ANONYMIZED_TELEMETRY",
                                            "DO_NOT_TRACK", "OLLAMA_MODELS", "OLLAMA_MAX_LOADED_MODELS")})
    if st.button("Test outbound network"):
        try:
            socket.create_connection(("1.1.1.1", 443), timeout=2).close()
            st.warning("Internet is reachable. For the offline demonstration, turn Wi-Fi off.")
        except OSError as e:
            st.success(f"No outbound connection possible ({e.__class__.__name__}). Running offline.")
    st.markdown("**Models**")
    st.json({m: model_manager.runtime_info(m) for m in (config.LLM_MODEL, config.LLM_FALLBACK_MODEL, config.EMBED_MODEL)})
    st.write("Loaded in Ollama now:", model_manager.loaded_ollama_models() or "none")
    st.markdown("**Index and prompts**")
    st.json(index.manifest() | {"qa_prompt": QA_PROMPT, "deviation_prompt": DEV_PROMPT}, expanded=False)
    st.markdown("**Latest evaluation runs**")
    runs = sorted((config.PROJECT_ROOT / "eval" / "runs").glob("*/summary.json"))[-6:]
    for p in reversed(runs):
        with st.expander(p.parent.name):
            st.json(json.loads(p.read_text()), expanded=False)
