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


TIMING_LABELS = {"retrieve_and_rerank": "retrieval", "retrieve": "retrieval", "llm": "model",
                 "support": "verification", "total": "total"}


def timing_text(timings: dict) -> str:
    return " · ".join(f"{TIMING_LABELS.get(k, k.replace('_', ' '))} {v:.1f} s" for k, v in timings.items())


def run_verdicts(summary: dict) -> str:
    """'main 6/6 · holdout 4/6' style: criteria passed per set (report-only metrics left out)."""
    parts = []
    for name, res in (summary.get("sets") or {}).items():
        v = [x for x in res.get("verdicts", {}).values() if x in ("PASS", "FAIL")]
        if v:
            parts.append(f"{name} {v.count('PASS')}/{len(v)}")
    if not parts and "criterion" in summary:
        parts.append("pass" if summary.get("refusal_rate") == 1.0 else "fail")
    return " · ".join(parts)


QA_STATUS = {
    "answered": "Answered from verified citations",
    "abstained_gate": "Not answered: no controlled document matched closely enough (model not called)",
    "abstained_model": "Not answered: the model found no answer in the sources",
    "abstained_unverified": "Not answered: no claim passed verification",
    "refused_refuse_action": "Refused: decision reserved for authorised QA personnel",
    "refused_refuse_injection": "Refused: instruction-like request",
    "refused_out_of_scope": "Refused: outside the tool's scope",
}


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

st.title("Deviation Investigation Co-pilot")
st.caption("Offline · open-weight models on this laptop · synthetic plant data · every output is a draft for QA review")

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
            if r.severity_rationale is not None and r.severity_rationale.supported:
                st.markdown(f"**Severity rationale.** {r.severity_rationale.statement}")
                for x in r.severity_rationale.citations:
                    st.caption(cite_line(x))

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
                st.markdown(f"- **{cp.type.capitalize()}** (hypothesis {cp.addresses_hypothesis}): {cp.action}")
            for f in r.capa_flags:
                st.error(f)

            st.subheader("Governing SOP sections")
            linked = {h.chunk.chunk_id: h.extra["linked_by"] for h in ctx.sop_hits if h.extra.get("linked_by")}
            by_section: dict[str, list] = {}
            for c in (c for c in r.governing_sops if c.valid):
                by_section.setdefault(c.chunk_id, []).append(c)
            for chunk_id, cs in by_section.items():
                origin = f" _(linked by QA in {', '.join(linked[chunk_id])})_" if chunk_id in linked else ""
                st.markdown(f"✅ **{cs[0].label or cs[0].source}**{origin}")
                for c in cs:
                    st.caption(f"“{c.quote}”")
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
                decision = st.radio("Decision", list(MEANINGS), format_func=lambda d: MEANINGS[d], index=None)
                comment = st.text_input("Comment (optional)")
                u = st.text_input("User name")
                pw = st.text_input("Password (re-enter to sign)", type="password")
                submitted = st.form_submit_button("Sign", type="primary")
                if submitted and decision is None:
                    st.error("Choose a decision before signing.")
                elif submitted:
                    try:
                        entry = sign_review(audit(), username=u, password=pw, case_id=r.case_id,
                                            draft_audit=r.audit, decision=decision, ai_text=ai_text,
                                            final_text=final, comment=comment)
                        st.success(f"Signed. Audit entry #{entry['seq']}, hash {entry['hash'][:16]}…")
                    except PermissionError as e:
                        st.error(str(e))
            st.caption(f"Draft audit entry #{r.audit['seq']} · prompt {DEV_PROMPT} · {timing_text(r.timings)}")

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
        st.caption(f"{QA_STATUS.get(res.status, res.status)} · audit entry #{res.audit['seq']} · prompt {QA_PROMPT}")

# ---------- audit trail ----------
with tab_audit:
    log = audit()
    ok, bad = log.verify()
    n_entries = len(log.entries(10_000))
    if ok:
        st.success(f"Hash chain verified: all {n_entries} entries intact.")
    else:
        st.error(f"Hash chain broken at entry #{bad}.")
    st.caption(f"Head hash: {log.head()}")
    st.dataframe([{"#": e["seq"], "time (UTC)": e["ts"], "user": e["actor"], "action": e["action"],
                   "hash": e["hash"][:16]} for e in log.entries(100)], hide_index=True, width="stretch")
    all_entries = log.entries(10_000)
    if all_entries:
        last = max(e["seq"] for e in all_entries)
        seq = st.number_input("Show entry #", min_value=1, max_value=last, value=last, step=1)
        match = [e for e in all_entries if e["seq"] == seq]
        if match:
            payload = match[0]["payload"]
            runtime = payload.get("runtime") or {}
            fields = {"case": payload.get("case_id"), "question": payload.get("question"),
                      "status": payload.get("status"), "meaning": payload.get("meaning") or payload.get("action_meaning"),
                      "signer": (payload.get("signer") or {}).get("full_name"), "model": payload.get("model"),
                      "model digest": (runtime.get("model_digest") or "")[:12] or None,
                      "prompt": payload.get("prompt_version"), "index": payload.get("index_version")}
            st.dataframe([{"field": k, "value": str(v)} for k, v in fields.items() if v],
                         hide_index=True, width="stretch")
            with st.expander("Full record (JSON)"):
                st.json(payload, expanded=False)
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
    st.subheader("Offline settings")
    expected = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "ANONYMIZED_TELEMETRY": "False",
                "DO_NOT_TRACK": "1", "OLLAMA_MAX_LOADED_MODELS": "1"}
    st.dataframe([{"setting": k, "value": os.environ.get(k), "expected": v,
                   "ok": "✅" if os.environ.get(k) == v else "❌"} for k, v in expected.items()]
                 + [{"setting": "OLLAMA_MODELS", "value": os.environ.get("OLLAMA_MODELS"), "expected": "inside the project",
                     "ok": "✅" if str(config.PROJECT_ROOT) in (os.environ.get("OLLAMA_MODELS") or "") else "❌"}],
                 hide_index=True, width="stretch")
    if st.button("Test outbound network"):
        try:
            socket.create_connection(("1.1.1.1", 443), timeout=2).close()
            st.warning("Internet is reachable. For the offline demonstration, turn Wi-Fi off.")
        except OSError as e:
            st.success(f"No outbound connection possible ({e.__class__.__name__}). Running offline.")

    st.subheader("Models")
    roles = {config.LLM_MODEL: "generator (default)", config.LLM_FALLBACK_MODEL: "generator (fallback)",
             config.EMBED_MODEL: "embeddings"}
    rows = []
    for m, role in roles.items():
        info = model_manager.runtime_info(m)
        rows.append({"model": m, "role": role, "digest": (info.get("model_digest") or "")[:12],
                     "runtime": f"Ollama {info.get('ollama_version')}"})
    rows.append({"model": Path(config.RERANK_MODEL).name, "role": "reranker and support check",
                 "digest": "953dc6f6 (local folder)", "runtime": "sentence-transformers"})
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(f"Loaded in Ollama now: {', '.join(model_manager.loaded_ollama_models()) or 'none'}")

    st.subheader("Index and prompts")
    man = index.manifest()
    st.dataframe([{"item": "index version", "value": man.get("index_version")},
                  {"item": "built at (UTC)", "value": man.get("built_at")},
                  {"item": "chunks (effective)", "value": f"{man.get('chunks')} ({man.get('effective_chunks')})"},
                  {"item": "closed deviations indexed", "value": str(man.get("history_records"))},
                  {"item": "Q&A prompt", "value": QA_PROMPT},
                  {"item": "deviation prompt", "value": DEV_PROMPT}],
                 hide_index=True, width="stretch")

    st.subheader("Latest evaluation runs")
    runs = sorted((config.PROJECT_ROOT / "eval" / "runs").glob("*/summary.json"))[-8:]
    if runs:
        summaries = [(p, json.loads(p.read_text())) for p in reversed(runs)]
        st.dataframe([{"run": p.parent.name, "criteria passed": run_verdicts(s),
                       "audit chain": "intact" if s.get("audit_chain_intact") else "broken"} for p, s in summaries],
                     hide_index=True, width="stretch")
        pick = st.selectbox("Show run summary", [p.parent.name for p, _ in summaries])
        st.json(next(s for p, s in summaries if p.parent.name == pick), expanded=1)
    else:
        st.caption("No evaluation run on this machine yet.")
