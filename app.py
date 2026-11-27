"""ForgeAI web UI (Streamlit): factory with interview + human checkpoint, run reports, chat runner.

    streamlit run app.py
"""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path

import requests
import streamlit as st

from forgeai.config import ROOT, Settings
from forgeai.docs import load_folder
from forgeai.intake import auto_ask, draft_requirements, groundability_guard, interview, requirements_markdown
from forgeai.llm import LLM, Budget, embeddings_available
from forgeai.retrieval import Retriever
from forgeai.schemas import Requirements

st.set_page_config(page_title="ForgeAI", page_icon="🛠️", layout="wide")
S = Settings()
RUNS = ROOT / "runs"
UPLOADS = ROOT / ".uploads"


def backend_ok() -> bool:
    if S.backend != "ollama":
        return True
    try:
        return requests.get(f"{S.ollama_url}/api/tags", timeout=3).ok
    except requests.RequestException:
        return False


with st.sidebar:
    st.title("🛠️ ForgeAI")
    st.caption("The agent that builds agents")
    st.markdown(f"**Backend:** `{S.backend}` {'🟢' if backend_ok() else '🔴 not reachable'}")
    st.markdown(f"**Factory/agent model:** `{S.model}`  \n**Judge model:** `{S.judge_model}`  \n**Embeddings:** `{S.embed_model}`")
    st.caption("Everything runs on small open models. A full build takes 30-90 min on a laptop CPU; "
               "the cache makes re-runs fast.")

tab_factory, tab_runs, tab_chat = st.tabs(["🏭 Factory", "📊 Run reports", "💬 Chat with an agent"])

# ============================================================================ factory
with tab_factory:
    st.header("Build an agent from a brief + documents")
    demos = {"(upload my own)": None, "HR policy assistant (demo)": ROOT / "demos/hr_policy",
             "Ship-spares procurement (demo)": ROOT / "demos/ship_spares"}
    pick = st.selectbox("Start from", list(demos))
    default_brief = (demos[pick] / "brief.txt").read_text(encoding="utf-8") if demos[pick] else ""
    brief = st.text_area("One-paragraph brief", default_brief, height=140)
    docs_dir = None
    if demos[pick]:
        docs_dir = demos[pick] / "docs"
        st.caption("Documents: " + ", ".join(p.name for p in sorted(docs_dir.iterdir())))
    else:
        files = st.file_uploader("Document folder (PDF, TXT, MD, CSV, DOCX, HTML, JSON)", accept_multiple_files=True)
        if files:
            docs_dir = UPLOADS / str(abs(hash(tuple(f.name for f in files))))
            shutil.rmtree(docs_dir, ignore_errors=True)
            docs_dir.mkdir(parents=True)
            for f in files:
                (docs_dir / Path(f.name).name).write_bytes(f.getvalue())
    run_name = st.text_input("Run name", "my_agent" if not demos[pick] else demos[pick].name + "_ui")

    ss = st.session_state
    if st.button("1 - Interview me", disabled=not (brief and docs_dir)):
        with st.spinner("Reading the documents and preparing clarifying questions..."):
            docs = load_folder(docs_dir)
            ss["docs_dir"], ss["brief"] = str(docs_dir), brief
            ss["questions"] = interview(LLM(S, S.model, Budget()), brief, docs, auto_ask, log=lambda *_: None)
            ss.pop("req", None)

    if ss.get("questions") is not None:
        st.subheader("Clarifying questions (max 5)")
        answers = []
        for i, q in enumerate(ss["questions"]):
            answers.append(st.text_input(q["question"], q["default"], key=f"q{i}", help=q["why"]))
        if st.button("2 - Draft requirements + groundability check"):
            with st.spinner("Drafting requirements and checking the documents support them..."):
                docs = load_folder(ss["docs_dir"])
                tr = [dict(q, answer=a, answered_by="requester" if a != q["default"] else "default")
                      for q, a in zip(ss["questions"], answers)]
                llm = LLM(S, S.model, Budget())
                emb = embeddings_available(S)
                r = Retriever(docs, {"chunk_size": 160, "chunk_overlap": 25, "top_k": 5, "mode": "hybrid" if emb else "bm25"},
                              embedder=LLM(S, S.embed_model, Budget()) if emb else None)
                req = draft_requirements(llm, ss["brief"], docs, tr)
                ss["req"] = groundability_guard(llm, req, docs, r, log=lambda *_: None,
                                                auditor=LLM(S, S.judge_model, Budget())).model_dump()

    if ss.get("req"):
        req = Requirements.model_validate(ss["req"])
        st.subheader("Human checkpoint - review and edit the requirements")
        if req.groundability_flagged:
            st.warning("Groundability flag: the documents cannot support " + ", ".join(req.ungroundable_topics)
                       + ". The agent will refuse these instead of guessing.")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(requirements_markdown(req))
        with c2:
            edited = st.text_area("requirements.json (editable)", json.dumps(ss["req"], indent=2), height=520)
        if st.button("3 - Approve and build", type="primary"):
            try:
                approved = Requirements.model_validate_json(edited)
            except Exception as e:  # noqa: BLE001
                st.error(f"Invalid requirements JSON: {e}")
                st.stop()
            approved.approved_by = "requester (web UI)"
            out = RUNS / run_name
            brief_file = out / "brief.txt"
            out.mkdir(parents=True, exist_ok=True)
            brief_file.write_text(ss["brief"], encoding="utf-8")

            def _run():
                from forgeai.pipeline import Factory

                Factory(str(brief_file), ss["docs_dir"], str(out), S, unattended=True, quiet=True,
                        approved_requirements=approved).run()

            threading.Thread(target=_run, daemon=True).start()
            ss["building"] = str(out)

    if ss.get("building"):
        out = Path(ss["building"])
        st.subheader(f"Build log - {out.name}")
        log_box = st.empty()
        logf = out / "run.log"
        for _ in range(3600):
            text = logf.read_text(encoding="utf-8") if logf.exists() else "starting..."
            log_box.code("\n".join(text.splitlines()[-40:]))
            if "DONE." in text or "Traceback" in text:
                st.success("Build finished - open the Run reports tab.")
                ss.pop("building")
                break
            time.sleep(3)

# =============================================================================== runs
with tab_runs:
    runs = sorted([p for p in RUNS.glob("*") if (p / "report.md").exists()], key=lambda p: p.name)
    if not runs:
        st.info("No finished runs yet.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name)
        hist = json.loads((run / "iteration_log.json").read_text(encoding="utf-8"))
        cols = st.columns(len(hist))
        for c, h in zip(cols, hist):
            sc = h["scorecard"]
            c.metric(f"Iteration {h['iteration']} ({h['decision']})", f"{(sc['pass_rate'] or 0) * 100:.0f}%",
                     help=h["change"])
        st.line_chart({"dev": [h["scorecard"]["dev_pass_rate"] for h in hist],
                       "holdout": [h["scorecard"]["holdout_pass_rate"] for h in hist]})
        sub = st.radio("View", ["report.md", "requirements.md", "agent.json", "evalset.json", "regression"], horizontal=True)
        if sub.endswith(".md"):
            st.markdown((run / sub).read_text(encoding="utf-8"))
        elif sub == "regression":
            regs = list(RUNS.glob(f"{run.name}*regression*/regression_report.md"))
            st.markdown(regs[0].read_text(encoding="utf-8") if regs else "No regression run for this agent.")
        else:
            st.json(json.loads((run / sub).read_text(encoding="utf-8")), expanded=1)

# =============================================================================== chat
with tab_chat:
    agents = sorted(RUNS.glob("*/agent.json")) + sorted((ROOT / "baseline").glob("*.json"))
    if not agents:
        st.info("No agents built yet.")
    else:
        apath = st.selectbox("Agent definition", agents, format_func=lambda p: str(p.relative_to(ROOT)))
        key = f"rt::{apath}"
        if key not in st.session_state:
            from forgeai.runtime import AgentRuntime

            with st.spinner("Loading agent (indexing documents)..."):
                st.session_state[key] = AgentRuntime.from_file(apath)
                st.session_state[key + "::hist"] = []
        rt = st.session_state[key]
        hist = st.session_state[key + "::hist"]
        st.caption(f"**{rt.defn.name}** - {rt.defn.description}  |  tools: "
                   f"{', '.join(t.name for t in rt.defn.tools) or 'none'}  |  retrieval: {rt.defn.retrieval.mode}, "
                   f"k={rt.defn.retrieval.top_k}")
        for m in hist:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m.get("meta"):
                    with st.expander("sources, tools, status"):
                        st.json(m["meta"])
        if q := st.chat_input("Ask the agent..."):
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"), st.spinner("thinking..."):
                res = rt.answer(q, history=[{"role": m["role"], "content": m["content"]} for m in hist])
                st.markdown(res["answer"])
                meta = {"status": res["status"], "citations": res["citations"], "sources": res["cited_sources"],
                        "tools": res["tool_calls"], "latency_s": res["latency_s"],
                        "retrieved": [r["chunk_id"] for r in res["retrieved"]]}
                with st.expander("sources, tools, status"):
                    st.json(meta)
            hist += [{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"], "meta": meta}]
