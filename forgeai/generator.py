"""Stage 3: produce a complete declarative agent definition from requirements + documents."""
from __future__ import annotations

import datetime as dt
import json
import re

from .docs import Document
from .llm import LLM, load_prompt
from .retrieval import content_terms
from .tools import PRECONDITION_TERMS, REGISTRY

# The requester's own words explicitly asking for the capability (strong signal, checked on brief + answers only)
STRONG_TERMS = {
    "csv_lookup": r"look ?up|catalog|part numbers?|price list|records? (of|for)|from the table",
    "calculator": r"work out|calculat|comput|order totals?|totals? (cost|price|value)|discount|how much would",
    "weather": r"weather|forecast|wind|sea state|swell",
    "current_date": r"today|current date|days until|days left|deadline|due date|expir",
}

PROMPT_STYLES = {
    "A_rules": "concise: one role sentence then a tight bullet list of rules",
    "B_procedure": "procedural: a numbered step-by-step answering procedure (check context -> decide answer/refuse -> cite)",
    "C_persona": "persona-first: describe the assistant as a careful specialist, then rules, then one short example refusal sentence",
}

OUTPUT_CONTRACT = {
    "format": "json",
    "schema": {
        "answer": "string - the reply shown to the user; for refusals a short polite explanation plus where to go",
        "citations": "list of document names (doc_id) the answer used; empty if refused",
        "refused": "boolean - true if the question is out of scope or the documents do not contain the answer",
        "confidence": "one of high | medium | low",
    },
    "rules": [
        "Return ONLY a JSON object with keys answer, citations, refused, confidence.",
        "Every factual sentence must come from the CONTEXT or TOOL RESULTS; cite their document names.",
        "If refused is true, the answer must not contain any policy facts or numbers.",
    ],
}


def requirements_text_for_need(req: dict) -> str:
    """Text used for deterministic tool preconditions. Deliberately EXCLUDES must_refuse_topics,
    so 'do not answer weather questions' can never cause a weather tool to be attached."""
    parts = [req.get("brief", ""), req.get("purpose", ""), req.get("scope", ""),
             " ".join(req.get("must_answer_topics", []))]
    parts += [q["answer"] for q in req.get("clarifying_qa", []) if q.get("source") == "requester"]
    return " ".join(parts).lower()


def select_tools(llm: LLM, req: dict, docs: list[Document]) -> list[dict]:
    """LLM proposes, rules dispose: attach a tool only if a hard precondition holds AND
    at least one of (LLM proposal, requirement flag) asks for it."""
    kinds = sorted({d.kind for d in docs})
    req_view = {k: req[k] for k in ("purpose", "scope", "audience", "must_answer_topics", "needs_calculation",
                                    "needs_current_date", "needs_weather", "needs_table_lookup") if k in req}
    msg = load_prompt("generator_tools", requirements=json.dumps(req_view, indent=1), kinds=", ".join(kinds),
                      registry=json.dumps({k: {"description": v["description"], "needed_when": v["needed_when"]}
                                           for k, v in REGISTRY.items()}, indent=1))
    data = llm.json([{"role": "user", "content": msg}], stage="generator", default={"tools": []}, required=["tools"])
    proposed = {t.get("name"): t for t in data.get("tools", []) if isinstance(t, dict)}
    need_text = requirements_text_for_need(req)
    flags = {"csv_lookup": req.get("needs_table_lookup"), "calculator": req.get("needs_calculation"),
             "weather": req.get("needs_weather"), "current_date": req.get("needs_current_date")}
    has_csv = any(d.kind == "csv" for d in docs)
    brief_text = req.get("brief", "").lower()  # requester's own words only (answers may be model-paraphrased)
    decisions = []
    for name in REGISTRY:
        p = proposed.get(name, {})
        llm_attach = bool(p.get("attach"))
        if name == "csv_lookup":
            pre = has_csv
            pre_note = "folder has CSV" if has_csv else "no CSV in folder"
        else:
            m = re.search(PRECONDITION_TERMS[name], need_text)
            pre = bool(m)
            pre_note = f"requirements mention '{m.group(0)}'" if m else "requirements never mention this need"
        strong = next((m for m in re.finditer(STRONG_TERMS[name], brief_text)
                       if not re.search(r"\b(not|no|never|without)\b|n't", brief_text[max(0, m.start() - 40):m.start()])), None)
        if strong and pre:
            pre_note += f"; requester's brief says '{strong.group(0)}'"
        attach = pre and (llm_attach or bool(flags[name]) or bool(strong))
        decisions.append({"name": name, "attach": attach, "llm_proposed": llm_attach,
                          "requirement_flag": bool(flags[name]), "precondition": pre_note,
                          "justification_quote": p.get("justification_quote", "")})
    return decisions


def retrieval_config(docs: list[Document]) -> dict:
    text_docs = [d for d in docs if d.kind != "csv"]
    avg = sum(len(d.text.split()) for d in text_docs) / max(1, len(text_docs))
    chunk = 140 if avg < 1500 else 180 if avg < 5000 else 240
    return {"mode": "hybrid", "chunk_words": chunk, "chunk_overlap": 35,
            "top_k": 5 if any(d.kind == "csv" for d in docs) else 4,
            "query_expansion": False, "min_coverage_gate": 0.0}


def draft_system_prompt(llm: LLM, req: dict, tools: list[str], style: str) -> str:
    req_view = {k: req[k] for k in ("agent_name", "purpose", "audience", "tone", "scope", "must_answer_topics",
                                    "must_refuse_topics", "escalation") if k in req}
    msg = load_prompt("generator_system_prompt", requirements=json.dumps(req_view, indent=1),
                      gaps=json.dumps(req.get("documented_gaps", [])), tools=", ".join(tools) or "none",
                      style=PROMPT_STYLES[style])
    data = llm.json([{"role": "user", "content": msg}], stage="generator", default={}, required=["system_prompt"],
                    max_tokens=900, temperature=0.3 if style != "A_rules" else 0.0)
    sp = (data or {}).get("system_prompt", "")
    if isinstance(sp, list):
        sp = "\n".join(map(str, sp))
    sp = str(sp).strip().lstrip(".… ").strip()
    if len(sp) < 80:  # model failed: deterministic template so the factory still ships something sane
        sp = template_prompt(req, tools)
    return ensure_guardrails(sp, req)


def template_prompt(req: dict, tools: list[str]) -> str:
    return (f"You are {req['agent_name']}, an assistant for {req['audience']}. Tone: {req['tone']}.\n"
            f"Scope: {req['scope']}\nRules:\n"
            "- Answer ONLY from the CONTEXT passages and TOOL RESULTS you are given, and cite document names.\n"
            f"- Refuse politely and point to {req['escalation']} for: {', '.join(req['must_refuse_topics'])}.\n"
            "- If the context does not contain the answer, say you do not know and escalate. Never guess.\n"
            "- Copy numbers, units and codes exactly as written.")


def ensure_guardrails(sp: str, req: dict) -> str:
    """Deterministic post-check: the generated prompt MUST contain the non-negotiables.
    Missing ones are appended rather than trusting the model to have included them."""
    add = []
    low = sp.lower()
    if "context" not in low:
        add.append("- Answer only from the provided CONTEXT and TOOL RESULTS.")
    esc_terms = [t for t in content_terms(req.get("escalation", "")) if len(t) > 3]
    if esc_terms and sum(t in low for t in esc_terms) / len(esc_terms) < 0.5:
        add.append(f"- When you cannot answer, say so and point the user to the escalation route: {req['escalation'].rstrip('.')}.")
    gaps = req.get("documented_gaps") or []
    if gaps and not all(g.lower()[:15] in low for g in gaps):
        add.append(f"- The documents do NOT cover: {'; '.join(gaps)}. For these, say so and escalate; never guess.")
    ex = req.get("unanswerable_examples") or {}
    if ex:
        add.append("- The documents cover some topics only partly. Explain what the documents state, but if the user asks for "
                   "specific values or records the documents do not contain (for example: "
                   + "; ".join(f'"{q}"' for q in list(ex.values())[:3]) + "), say they are not in the documents and escalate.")
    return sp + ("\n" + "\n".join(add) if add else "")


def build_definition(req: dict, docs: list[Document], doc_folder: str, tool_decisions: list[dict],
                     system_prompt: str, prompt_style: str) -> dict:
    return {
        "forgeai_definition_version": 1,
        "name": req["agent_name"],
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "purpose": req["purpose"],
        "audience": req["audience"],
        "system_prompt": system_prompt,
        "prompt_style": prompt_style,
        "retrieval": retrieval_config(docs),
        "tools": [t["name"] for t in tool_decisions if t["attach"]],
        "tool_decisions": tool_decisions,
        "output_contract": OUTPUT_CONTRACT,
        "knowledge": {"doc_folder": doc_folder, "documents": [d.doc_id for d in docs]},
        "generation": {"temperature": 0.1, "max_tokens": 450},
        "scope_guard": {"must_refuse_topics": req["must_refuse_topics"],
                        "documented_gaps": req.get("documented_gaps", []), "escalation": req["escalation"]},
        "changelog": [],
    }
