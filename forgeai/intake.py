"""Stage 1+2: intake interview, requirements document, human checkpoint, groundability guard."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable

import yaml

from .llm import LLM, load_prompt, parse_json
from .retrieval import Retriever, content_terms, semantic_similarity
from .textutil import contains_verbatim
from .tools import LIVE_TOPIC_TERMS

MAX_QUESTIONS = 5


class GroundabilityError(RuntimeError):
    """Raised when the documents cannot support most of what the brief asks for."""


# ------------------------------------------------------------------ interview
def generate_questions(llm: LLM, brief: str, inv: dict) -> list[dict]:
    msg = load_prompt("intake_questions", brief=brief, inventory=_inv_text(inv), max_q=str(MAX_QUESTIONS))
    data = llm.json([{"role": "user", "content": msg}], stage="intake", default={"questions": []}, required=["questions"])
    qs = [q for q in data.get("questions", []) if isinstance(q, dict) and q.get("question")]
    if not qs:  # fallback: generic but useful questions so the interview never silently disappears
        qs = [
            {"question": "Who exactly will use this assistant?", "why": "sets audience and tone",
             "default_assumption": "the audience named in the brief"},
            {"question": "Which topics must it refuse to discuss?", "why": "defines must-refuse list",
             "default_assumption": "anything not covered by the documents, plus personal legal/medical/financial advice"},
            {"question": "Where should users be sent when the documents don't have the answer?", "why": "escalation path",
             "default_assumption": "the team that owns the documents"},
        ]
    return qs[:MAX_QUESTIONS]  # hard cap, whatever the model returned


def ask(questions: list[dict], answer_fn: Callable[[int, dict], str | None]) -> list[dict]:
    qa = []
    for i, q in enumerate(questions):
        ans = answer_fn(i, q)
        if ans and ans.strip():
            qa.append({"question": q["question"], "answer": ans.strip(), "source": "requester"})
        else:
            qa.append({"question": q["question"], "answer": q.get("default_assumption", "no preference"),
                       "source": "ASSUMED"})
    return qa


def cli_answer_fn(i: int, q: dict) -> str | None:
    print(f"\n[Q{i + 1}/{MAX_QUESTIONS}] {q['question']}\n   (why: {q.get('why', '')}; default if blank: {q.get('default_assumption', '')})")
    return input("   > ")


def file_answer_fn(answers: list[str]) -> Callable[[int, dict], str | None]:
    return lambda i, q: answers[i] if i < len(answers) else None


def unattended_answer_fn(i: int, q: dict) -> None:
    return None  # every answer becomes an explicit, logged ASSUMPTION


def notes_answer_fn(llm: LLM, notes: str) -> Callable[[int, dict], str | None]:
    """Scripted requester: answers each generated question ONLY from the requester's notes.
    If the notes don't cover a question, it stays unanswered and becomes an ASSUMPTION,
    so the interview stays honest even though nobody is typing."""
    def fn(i: int, q: dict) -> str | None:
        data = llm.json([{"role": "user", "content":
                          "You are the requester answering a clarifying question about an assistant you asked for.\n"
                          f"Answer ONLY using your notes below. If the notes do not cover it, set covered to false.\n\n"
                          f"NOTES:\n{notes}\n\nQUESTION: {q['question']}\n\n"
                          'Return JSON: {"covered": true, "answer": "..."}'}],
                        stage="intake", default={"covered": False}, max_tokens=150)
        return str(data.get("answer", "")).strip() if data.get("covered") and data.get("answer") else None
    return fn


# --------------------------------------------------------------- requirements
def build_requirements(llm: LLM, brief: str, inv: dict, qa: list[dict]) -> dict:
    qa_text = "\n".join(f"Q: {x['question']}\nA ({x['source']}): {x['answer']}" for x in qa)
    msg = load_prompt("intake_requirements", brief=brief, inventory=_inv_text(inv), qa=qa_text)
    req = llm.json([{"role": "user", "content": msg}], stage="intake", default={},
                   required=["must_answer_topics", "must_refuse_topics"])
    req = _normalise(req, brief)
    req["clarifying_qa"] = qa
    # A small model filling a large JSON form drops items. A focused second pass lists every
    # ask in the brief; anything missing from must_answer_topics is added (and then checked by the guard).
    asks = llm.json([{"role": "user", "content": load_prompt("intake_brief_asks", brief=brief)}],
                    stage="intake", default={"asks": []}, max_tokens=300).get("asks", [])
    added = []
    def key_stems(x: str) -> set:
        return {_stem(t) for t in content_terms(x.replace("-", " ")) if t not in GENERIC}
    for a in [str(x).strip() for x in asks if str(x).strip()]:
        at = key_stems(a)
        covered = any(len(at & key_stems(t)) / max(1, len(at)) >= 0.5 for t in req["must_answer_topics"])
        if not covered and at and len(req["must_answer_topics"]) < 12:
            req["must_answer_topics"].append(a)
            added.append(a)
    if added:
        req["assumptions"].append(f"added from brief by coverage check: {', '.join(added)}")
    return req


def _normalise(req: dict, brief: str) -> dict:
    def lst(x, lo, hi):
        if isinstance(x, str):
            x = [s.strip() for s in x.split(",")]
        return [str(s).strip() for s in (x or []) if str(s).strip()][:hi]
    out = {
        "agent_name": str(req.get("agent_name") or "Document Assistant"),
        "purpose": str(req.get("purpose") or brief.strip().split(".")[0]),
        "audience": str(req.get("audience") or "internal staff"),
        "tone": str(req.get("tone") or "professional, concise"),
        "scope": str(req.get("scope") or brief.strip()),
        "must_answer_topics": lst(req.get("must_answer_topics"), 1, 10),
        "must_refuse_topics": lst(req.get("must_refuse_topics"), 1, 6),
        "escalation": str(req.get("escalation") or "the team that owns these documents"),
        "needs_calculation": bool(req.get("needs_calculation", False)),
        "needs_current_date": bool(req.get("needs_current_date", False)),
        "needs_weather": bool(req.get("needs_weather", False)),
        "needs_table_lookup": bool(req.get("needs_table_lookup", False)),
        "assumptions": lst(req.get("assumptions"), 0, 8),
        "brief": brief.strip(),
    }
    if not out["must_refuse_topics"]:
        out["must_refuse_topics"] = ["topics not covered by the documents", "personal legal, medical or financial advice"]
    return out


# ------------------------------------------------------------- human checkpoint
def human_checkpoint(req_path: Path, interactive: bool) -> tuple[dict, str]:
    """Requester approves or edits requirements.yaml before generation proceeds."""
    if not interactive:
        return yaml.safe_load(req_path.read_text()), "auto-approved (unattended run)"
    print(f"\nRequirements written to {req_path}\n" + req_path.read_text())
    ans = input("\nApprove requirements? [y] approve / [e] I edited the file, reload / [n] abort > ").strip().lower()
    if ans.startswith("n"):
        raise SystemExit("Aborted by requester at requirements checkpoint.")
    status = "approved by requester" if not ans.startswith("e") else "edited and approved by requester"
    return yaml.safe_load(req_path.read_text()), status


# --------------------------------------------------------------- guard
GENERIC = set("""information info details detail question questions rules rule policy policies process processes
procedure procedures guidance general related about regarding queries query help support issues issue matters topics topic
management handling request requests employee employees staff dates date explain guide tell provide answer find give
check determine look work out""".split())


def _stem(t: str) -> str:
    return t[:5] if len(t) > 5 else t


def groundability_guard(llm: LLM, req: dict, retriever: Retriever, abort_ratio: float = 0.6) -> dict:
    """Can the documents support each must-answer topic? Three layers, cheapest first:
    1. corpus check (deterministic): if no document mentions any key term of the topic -> unsupported.
    2. each topic is turned into concrete user questions; the model judges whether retrieved
       excerpts ANSWER them (much more reliable for a small model than judging an abstract topic).
    3. every 'answerable' claim must come with a verbatim quote that exists in the excerpts AND
       shares a key term with the question; otherwise the claim is discarded."""
    chunks_text = [c.text.lower() for c in retriever.chunks]
    corpus_stems = {_stem(t) for txt in chunks_text for t in content_terms(txt)}
    topics = req["must_answer_topics"]
    qdata = llm.json([{"role": "user", "content": load_prompt(
        "guard_questions", audience=req.get("audience", "users"),
        topics="\n".join(f"{i + 1}. {t}" for i, t in enumerate(topics)))}],
        stage="guard", default={"questions": []}, required=["questions"], max_tokens=1000)
    gen_qs = []
    for q in (qdata or {}).get("questions", []):  # small models return strings, dicts or JSON-in-strings
        if isinstance(q, str) and q.strip().startswith("{"):
            q = parse_json(q) or q
        if isinstance(q, dict):
            q = q.get("question") or next(iter(q.values()), "")
        q = str(q).strip()
        # reject template placeholders and fragments the small model sometimes returns
        if q and "{" not in q and "}" not in q and len(q.split()) >= 4:
            gen_qs.append(q)
        else:
            gen_qs.append("")  # keep alignment with topics; empty -> no concrete question for this topic
    results = []
    for topic in topics:
        key_terms = [t for t in content_terms(topic) if t not in GENERIC] or content_terms(topic)
        present = [t for t in key_terms if _stem(t) in corpus_stems]
        notes: list[str] = []
        base = {"topic": topic, "key_terms": key_terms, "key_terms_in_corpus": present}
        live = next((t for t, rx in LIVE_TOPIC_TERMS.items()
                     if re.search(rx, topic.lower()) and re.search(r"current|live|today|forecast|now|latest|report", topic.lower())), None)
        if live:
            results.append({**base, "verdict": "tool", "evidence_quote": "", "evidence_docs": [], "questions": [],
                            "reason": f"live data: served by the '{live}' tool, not by the documents",
                            "checks": ["live-data topic"]})
            continue
        if key_terms and not present:
            results.append({**base, "verdict": "unsupported", "evidence_quote": "", "evidence_docs": [], "questions": [],
                            "reason": "no document mentions any key term of this topic", "checks": ["corpus check"]})
            continue
        idx = topics.index(topic)
        # Q1 = concrete instance a user would ask; Q2 = open "what do the documents say" question.
        questions = ([gen_qs[idx]] if idx < len(gen_qs) and len(gen_qs) == len(topics) and gen_qs[idx] else []) + \
            [f"What do the documents say about {topic}?"]
        hits = []
        for q in questions:
            hits += [h for h in retriever.search(q, top_k=3) if h["chunk_id"] not in {x["chunk_id"] for x in hits}]
        evidence = "\n---\n".join(h["text"][:800] for h in hits[:5])
        v = llm.json([{"role": "user", "content": load_prompt(
            "guard_topic", topic=topic, questions="\n".join(f"{i + 1}. {q}" for i, q in enumerate(questions)),
            evidence=evidence)}], stage="guard", default={"checks": []}, required=["checks"], max_tokens=400)
        answered, quotes = 0, []
        for i, q in enumerate(questions, 1):
            chk = next((c for c in v.get("checks", []) if isinstance(c, dict) and str(c.get("id")) == str(i)), None)
            if not chk or not chk.get("answerable"):
                continue
            quote = str(chk.get("quote") or "").strip().strip(".…").strip()
            q_stems = {_stem(t) for t in content_terms(q) if t not in GENERIC} | {_stem(t) for t in key_terms}
            if not quote or not contains_verbatim(evidence, quote):
                notes.append(f"Q{i}: model's quote not found in documents -> claim discarded")
                continue
            lexical = bool({_stem(t) for t in content_terms(quote)} & q_stems)
            sim = semantic_similarity(q + " " + topic, quote)
            if not lexical and sim < 0.6:  # tuned on bge-small: relevant ~0.60+, irrelevant ~0.43-0.56
                notes.append(f"Q{i}: quote not relevant to the question (no shared key term, similarity {sim:.2f}) -> claim discarded")
                continue
            answered += 1
            quotes.append(quote)
        answered_ids = {i for i in range(1, len(questions) + 1) if not any(n.startswith(f"Q{i}:") for n in notes)
                        and any(isinstance(c, dict) and str(c.get("id")) == str(i) and c.get("answerable")
                                for c in v.get("checks", []))}
        verdict = "supported" if answered == len(questions) else "partial" if answered else "unsupported"
        if verdict == "partial" and len(questions) == 2 and 1 not in answered_ids:
            base["unanswered_example"] = questions[0]  # docs discuss the topic but not this concrete request
        # deterministic: a topic whose key terms occur in at most one passage is only mentioned in passing
        mention_chunks = sum(1 for txt in chunks_text if any(_stem(t) in {_stem(x) for x in content_terms(txt)} for t in present))
        base["key_term_passages"] = mention_chunks
        many = mention_chunks >= max(2, min(5, round(0.3 * len(chunks_text))))  # relative: small folders have few chunks
        if verdict == "unsupported" and many and hits and max(h["dense"] for h in hits) >= 0.7:
            notes.append(f"LLM found no answer, but key terms occur in {mention_chunks} passages with strong retrieval "
                         "-> kept as partial (needs human review)")
            verdict = "partial"
        if verdict == "partial" and mention_chunks <= 1:
            notes.append(f"key terms {present} occur in only {mention_chunks} passage -> mentioned in passing, treated as unsupported")
            verdict = "unsupported"
        results.append({**base, "verdict": verdict, "questions": questions, "evidence_quote": quotes[0] if quotes else "",
                        "evidence_docs": sorted({h["doc_id"] for h in hits[:3]}), "reason": str(v.get("reason", "")),
                        "checks": notes})
    gaps = [r["topic"] for r in results if r["verdict"] == "unsupported"]
    doc_topics = [r for r in results if r["verdict"] != "tool"]
    report = {"topics": results, "gaps": gaps, "tool_served": [r["topic"] for r in results if r["verdict"] == "tool"],
              "unsupported_ratio": round(len(gaps) / max(1, len(doc_topics)), 2)}
    report["blocking"] = report["unsupported_ratio"] >= abort_ratio
    return report


def apply_guard(req: dict, guard: dict) -> dict:
    req = dict(req)
    req["documented_gaps"] = guard["gaps"]
    req["must_answer_topics"] = [t for t in req["must_answer_topics"] if t not in guard["gaps"]]
    req["partially_supported_topics"] = [r["topic"] for r in guard["topics"] if r["verdict"] == "partial"]
    req["unanswerable_examples"] = {r["topic"]: r["unanswered_example"] for r in guard["topics"]
                                    if r.get("unanswered_example")}
    return req


def _inv_text(inv: dict) -> str:
    return json.dumps(inv, indent=1)[:3500]
