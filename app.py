"""ForgeAI web UI (Streamlit): run the factory, browse run artifacts, chat with any produced agent.

  streamlit run app.py
"""
import json
import shutil
import tempfile
import time
from pathlib import Path

import streamlit as st
import yaml

from forgeai.llm import LLM
from forgeai.runtime import Agent, load_definition

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
st.set_page_config(page_title="ForgeAI: the agent that builds agents", layout="wide")


def list_runs():
    return sorted(p.parent for p in RUNS.glob("*/agent_definition.yaml"))


st.title("ForgeAI")
st.caption("Brief + documents in → a tested agent, its eval set, and an honest quality report out.")
# Streamlit Cloud secrets -> environment (root-level secrets are also exported, this makes it explicit)
try:
    import os
    for _k in ("FORGE_BASE_URL", "FORGE_MODEL", "FORGE_API_KEY"):
        if _k in st.secrets and not os.getenv(_k):
            os.environ[_k] = str(st.secrets[_k])
except Exception:
    pass


@st.cache_data(ttl=60, show_spinner=False)
def backend_online(base_url: str, model: str) -> bool:
    try:
        LLM(base_url=base_url, model=model, timeout=4).client.with_options(max_retries=0).models.list()
        return True
    except Exception:
        return False


llm_probe = LLM()
ONLINE = backend_online(llm_probe.base_url, llm_probe.model)
st.sidebar.markdown(f"**Model backend** {'🟢 online' if ONLINE else '🔴 offline'}\n\n`{llm_probe.model}`\n\n`{llm_probe.base_url}`")
st.sidebar.caption("Set FORGE_BASE_URL / FORGE_MODEL / FORGE_API_KEY to switch (Ollama, llama.cpp, Groq).")
if not ONLINE:
    st.info("**Browse mode:** no model backend is reachable, so building agents and live chat are disabled. "
            "The Runs tab shows the committed demo runs, and the Chat tab replays the agents' **recorded answers** "
            "from their eval runs. Set `FORGE_BASE_URL`, `FORGE_MODEL` and `FORGE_API_KEY` to enable everything.")

tab_build, tab_runs, tab_chat = st.tabs(["🏭 Build an agent", "📊 Runs & reports", "💬 Chat with an agent"])

# ------------------------------------------------------------------ build
with tab_build:
    c1, c2 = st.columns([3, 2])
    with c1:
        demo = st.selectbox("Start from", ["(my own brief)", "hr_policy", "ship_spares"])
        default_brief = (ROOT / "demos" / demo / "brief.txt").read_text() if demo != "(my own brief)" else ""
        brief = st.text_area("One-paragraph brief", value=default_brief, height=150)
        notes = st.text_area("Requester notes (used to answer the interviewer's clarifying questions; leave blank "
                             "to run fully unattended with logged assumptions)",
                             value=(yaml.safe_load((ROOT / "demos" / demo / "requester.yaml").read_text())["requester_notes"]
                                    if demo != "(my own brief)" else ""), height=140)
    with c2:
        uploads = st.file_uploader("Documents (PDF, TXT, MD, CSV, DOCX)", accept_multiple_files=True)
        run_name = st.text_input("Run name", value=f"{demo if demo != '(my own brief)' else 'custom'}_{time.strftime('%m%d_%H%M')}")
        iters = st.slider("Max optimizer iterations", 0, 3, 3)
        tournament = st.checkbox("Prompt tournament (3 candidate prompts)", value=False)
        quick = st.checkbox("Quick mode (small eval set)", value=False)
    if st.button("Run the factory", type="primary", disabled=not brief.strip() or not ONLINE):
        if uploads:
            folder = Path(tempfile.mkdtemp(prefix="forge_docs_"))
            for f in uploads:
                (folder / f.name).write_bytes(f.getbuffer())
            keep = RUNS / run_name / "docs"
            keep.mkdir(parents=True, exist_ok=True)
            for f in folder.iterdir():
                shutil.copy(f, keep / f.name)
            folder = keep
        elif demo != "(my own brief)":
            folder = ROOT / "demos" / demo / "docs"
        else:
            st.error("Upload documents or pick a demo.")
            st.stop()
        log_box = st.empty()
        lines = []

        def log(msg):
            lines.append(str(msg))
            log_box.code("\n".join(lines[-40:]))

        from forgeai.pipeline import run_factory
        try:
            run_factory(brief, str(folder), str(RUNS / run_name), mode="unattended",
                        answers={"requester_notes": notes} if notes.strip() else None,
                        max_iters=iters, tournament=tournament, quick=quick, log=log)
            st.success(f"Done. Open the '{run_name}' run in the Runs tab, or chat with it.")
        except Exception as e:  # surface guard aborts etc. clearly
            st.error(f"{type(e).__name__}: {e}")

# ------------------------------------------------------------------ runs
with tab_runs:
    runs = list_runs()
    if not runs:
        st.info("No runs yet.")
    else:
        run = st.selectbox("Run", runs, format_func=lambda p: p.name)
        sc = json.loads((run / "05_scorecard.json").read_text())
        m = st.columns(4)
        m[0].metric("Holdout pass (final)", f"{sc['holdout_final']['pass_rate']:.0%}",
                    f"{(sc['holdout_final']['pass_rate'] - sc['holdout_baseline']['pass_rate']) * 100:+.0f} pts vs baseline")
        if "dev_final" in sc:
            dev_final = sc["dev_final"]["pass_rate"]
        else:  # older runs: last iteration may be a reverted attempt, so recompute from per-case results
            res = [r for r in json.loads((run / "06_case_results.json").read_text())["final"] if r["split"] == "dev"]
            dev_final = sum(r["passed"] for r in res) / max(1, len(res))
        m[1].metric("Dev pass (final)", f"{dev_final:.0%}")
        m[2].metric("Judge calibration", f"{sc['judge_calibration']:.0%}")
        m[3].metric("LLM calls (live + cached)", sc["usage"]["calls"] + sc["usage"].get("cache_hits", 0))
        st.markdown((run / "REPORT.md").read_text())
        with st.expander("Agent definition (YAML)"):
            st.code((run / "agent_definition.yaml").read_text(), language="yaml")
        with st.expander("Requirements"):
            st.code((run / "01_requirements.yaml").read_text(), language="yaml")
        with st.expander("Generated eval set"):
            st.json(json.loads((run / "03_evalset.json").read_text())["cases"])

# ------------------------------------------------------------------ chat
with tab_chat:
    runs = list_runs()
    if runs:
        run = st.selectbox("Agent", runs, format_func=lambda p: p.name, key="chat_run")
        if not ONLINE:
            res = json.loads((run / "06_case_results.json").read_text())["final"]
            cases = {c["id"]: c for c in json.loads((run / "03_evalset.json").read_text())["cases"]}
            st.caption("Recorded answers from this agent's eval run (live chat needs a model backend).")
            pick = st.selectbox("Question", res, format_func=lambda r: f"{r['id']} · {r['question']}")
            with st.chat_message("user"):
                st.markdown(pick["question"])
            with st.chat_message("assistant"):
                st.markdown(("🛑 " if pick["refused"] else "") + pick["answer"]
                            + (f"\n\n_sources: {', '.join(pick['citations'])}_" if pick.get("citations") else ""))
                if pick.get("tool_calls"):
                    st.caption("tools used: " + ", ".join(pick["tool_calls"]))
            c = cases.get(pick["id"], {})
            verdict = "✅ passed" if pick["passed"] else f"❌ failed: {pick.get('category')}, {pick.get('diagnosis', '')}"
            st.markdown(f"**Judge verdict:** {verdict}")
            if c.get("key_facts"):
                st.caption("expected key facts: " + "; ".join(c["key_facts"]))
            st.stop()
        key = f"agent::{run}"
        if key not in st.session_state:
            st.session_state[key] = Agent(load_definition(run / "agent_definition.yaml"), LLM(), base_dir=run)
            st.session_state[key + "::hist"] = []
        agent, hist = st.session_state[key], st.session_state[key + "::hist"]
        st.caption(f"{agent.d['name']} · tools: {', '.join(agent.d['tools']) or 'none'} · {len(agent.docs)} documents")
        for m in hist:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
        if q := st.chat_input("Ask the agent"):
            with st.chat_message("user"):
                st.markdown(q)
            with st.chat_message("assistant"):
                with st.spinner("thinking"):
                    t = agent.answer(q, [{"role": h["role"], "content": h["content"]} for h in hist])
                body = t["answer"] + (f"\n\n_sources: {', '.join(t['citations'])}_" if t.get("citations") else "")
                if t["refused"]:
                    body = "🛑 " + body
                st.markdown(body)
                if t.get("tool_calls"):
                    st.caption(" · ".join(f"{c['tool']}({c['args']})" for c in t["tool_calls"]))
            hist += [{"role": "user", "content": q}, {"role": "assistant", "content": t["answer"]}]
