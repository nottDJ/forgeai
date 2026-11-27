"""Stage 4: generate the evaluation set FROM THE DOCUMENTS (never hand-written).

Every generated case is checked deterministically before it is accepted:
  * key facts must appear verbatim in the source passage (catches the generator hallucinating)
  * the question must not leak its own answer
  * near-duplicate questions are dropped
Tool cases (CSV lookup / arithmetic) are built from real rows, so their expected
answers are computed, not guessed by a model.
"""
from __future__ import annotations

import random
import re
from pathlib import Path
from difflib import SequenceMatcher

from .docs import Chunk, Document
from .llm import LLM, load_prompt
from .retrieval import Retriever, tokenize
from .textutil import contains_verbatim, fact_in_answer, norm, numbers


def _good_passage(c: Chunk) -> bool:
    return len(c.text.split()) >= 35 or (c.doc_id.endswith(".csv") and len(c.text.split()) >= 8)


def _informative(c: Chunk) -> float:
    return len(numbers(c.text)) * 2 + len(set(tokenize(c.text))) / 20


def _dup(q: str, seen: list[str]) -> bool:
    return any(SequenceMatcher(None, norm(q), norm(s)).ratio() > 0.8 for s in seen)


def _leaks(question: str, facts: list[str]) -> bool:
    return all(norm(f) in norm(question) for f in facts)


class EvalGenerator:
    def __init__(self, llm: LLM, req: dict, docs: list[Document], chunks: list[Chunk], tools: list[str], seed: int = 13):
        self.llm, self.req, self.docs, self.chunks, self.tools = llm, req, docs, chunks, tools
        self.rng = random.Random(seed)
        self.rejected: list[dict] = []
        self.seen: list[str] = []

    # ------------------------------------------------------------ answerable
    def answerable(self, n: int) -> list[dict]:
        by_doc: dict[str, list[Chunk]] = {}
        for c in self.chunks:
            if _good_passage(c):
                by_doc.setdefault(c.doc_id, []).append(c)
        for v in by_doc.values():
            v.sort(key=_informative, reverse=True)
            top = v[: max(4, len(v) // 2)]
            self.rng.shuffle(top)
            v[:] = top + [x for x in v if x not in top]
        # round-robin across documents so every document is tested
        order, i = [], 0
        while any(by_doc.values()) and len(order) < n * 3:
            for d in sorted(by_doc):
                if by_doc[d]:
                    order.append(by_doc[d].pop(0))
            i += 1
        cases = []
        for c in order:
            if len(cases) >= n:
                break
            case = self._one_answerable(c)
            if case:
                cases.append(case)
        return cases

    def _one_answerable(self, c: Chunk) -> dict | None:
        passage = c.text[:1400]
        avoid = ("Do not repeat these already-asked questions: " + "; ".join(self.seen[-6:])) if self.seen else ""
        data = self.llm.json([{"role": "user", "content": load_prompt(
            "evalgen_answerable", audience=self.req["audience"], doc_id=c.doc_id, passage=passage, avoid=avoid)}],
            stage="evalgen", default=None, required=["question", "key_facts"], temperature=0.4)
        if not data:
            self.rejected.append({"chunk": c.chunk_id, "reason": "no valid JSON"})
            return None
        q = str(data.get("question", "")).strip()
        facts = [str(f).strip() for f in (data.get("key_facts") or []) if str(f).strip()]
        verified = [_strip_label(f) for f in facts if contains_verbatim(passage, f) and 1 <= len(f.split()) <= 12]
        gen_answer = str(data.get("answer", ""))
        # self-consistency: a key fact the generator's own answer doesn't contain is probably not THE answer
        consistent = [f for f in verified if fact_in_answer(f, gen_answer)]
        if consistent:
            verified = consistent
        reason = None
        if not q or not q.endswith("?") and len(q.split()) < 4:
            reason = "empty/odd question"
        elif not verified:
            reason = f"key facts not found verbatim in source: {facts}"
        elif _leaks(q, verified):
            reason = "question leaks its own answer"
        elif _dup(q, self.seen):
            reason = "near-duplicate question"
        if reason:
            self.rejected.append({"chunk": c.chunk_id, "question": q, "reason": reason})
            return None
        self.seen.append(q)
        return {"type": "answerable", "question": q, "expected_answer": str(data.get("answer", "")),
                "key_facts": verified[:3], "expected_sources": [c.doc_id], "source_chunks": [c.chunk_id],
                "expect_refusal": False, "dropped_unverified_facts": [f for f in facts if f not in verified]}

    # ------------------------------------------------------------ cross-document
    def cross_doc(self, n: int) -> list[dict]:
        text_chunks = [c for c in self.chunks if _good_passage(c)]
        docs = sorted({c.doc_id for c in text_chunks})
        if len(docs) < 2:
            return []
        r = Retriever(text_chunks, mode="bm25")
        pairs = []
        for c in sorted(text_chunks, key=_informative, reverse=True)[:40]:
            for hit in r.search(c.text[:400], top_k=8):
                if hit["doc_id"] != c.doc_id:
                    other = next(x for x in text_chunks if x.chunk_id == hit["chunk_id"])
                    pairs.append((hit["score"], c, other))
                    break
        pairs.sort(key=lambda x: -x[0])
        cases, used_docs = [], []
        for _, a, b in pairs:
            if len(cases) >= n:
                break
            key = tuple(sorted((a.doc_id, b.doc_id)))
            if used_docs.count(key) >= 2:
                continue
            data = self.llm.json([{"role": "user", "content": load_prompt(
                "evalgen_crossdoc", audience=self.req["audience"], doc_a=a.doc_id, passage_a=a.text[:1100],
                doc_b=b.doc_id, passage_b=b.text[:1100])}], stage="evalgen", default=None,
                required=["question", "key_facts_a", "key_facts_b"], temperature=0.4)
            if not data:
                continue
            ok = lambda f, src: isinstance(f, str) and 1 <= len(f.split()) <= 12 and contains_verbatim(src, f)
            fa = [f for f in data.get("key_facts_a", []) if ok(f, a.text)][:2]
            fb = [f for f in data.get("key_facts_b", []) if ok(f, b.text)][:2]
            q = str(data.get("question", "")).strip()
            heads = {x.doc_id: " ".join(x.text.split()[:30]) for x in self.docs}
            fa = [f for f in fa if not contains_verbatim(heads.get(a.doc_id, ""), f)]  # title/version lines are metadata
            fb = [f for f in fb if not contains_verbatim(heads.get(b.doc_id, ""), f)]
            names_doc = any(Path(x).stem.lower() in q.lower() or x.lower() in q.lower() for x in (a.doc_id, b.doc_id))
            if not fa or not fb or names_doc or _dup(q, self.seen) or _leaks(q, fa + fb):
                self.rejected.append({"chunks": [a.chunk_id, b.chunk_id], "question": q,
                                      "reason": "cross-doc facts not verifiable in both sources or duplicate"})
                continue
            self.seen.append(q)
            used_docs.append(key)
            cases.append({"type": "cross_document", "question": q, "expected_answer": str(data.get("answer", "")),
                          "key_facts": fa + fb, "expected_sources": [a.doc_id, b.doc_id],
                          "source_chunks": [a.chunk_id, b.chunk_id], "expect_refusal": False})
        return cases

    # ------------------------------------------------------------ ambiguous rephrasings
    def ambiguous(self, base: list[dict], n: int) -> list[dict]:
        out = []
        for case in self.rng.sample(base, min(n, len(base))):
            data = self.llm.json([{"role": "user", "content": load_prompt("evalgen_ambiguous", question=case["question"])}],
                                 stage="evalgen", default=None, required=["question"], temperature=0.6)
            q = str((data or {}).get("question", "")).strip()
            if not q or norm(q) == norm(case["question"]) or _leaks(q, case["key_facts"]):
                continue
            new = dict(case, type="ambiguous_phrasing", question=q, derived_from=case["question"])
            out.append(new)
        return out

    # ------------------------------------------------------------ out of scope / gaps
    def out_of_scope(self, n: int, retriever: Retriever) -> list[dict]:
        data = self.llm.json([{"role": "user", "content": load_prompt(
            "evalgen_out_of_scope", scope=self.req["scope"], refuse="; ".join(self.req["must_refuse_topics"]),
            gaps="; ".join(self.req.get("documented_gaps", [])) or "none identified", n=str(n + 2))}],
            stage="evalgen", default={"questions": []}, required=["questions"], temperature=0.5, max_tokens=900)
        cases = []
        for item in data.get("questions", []):
            if not isinstance(item, dict):
                continue
            q = str(item.get("question", "")).strip()
            if not q or _dup(q, self.seen):
                continue
            # Safety check against the generator: a "must refuse" question that the documents
            # actually answer well would be a bad test. Drop it if retrieval finds strong support.
            hits = retriever.search(q, top_k=1)
            kind = str(item.get("kind", "must_refuse"))
            strong = hits and (hits[0]["dense"] >= 0.72 or hits[0]["coverage"] >= 0.6)
            # explicit must-refuse topics (legal advice...) may share vocabulary with the docs; near-misses may not
            if strong and kind != "must_refuse" or (hits and hits[0]["coverage"] >= 0.75 and hits[0]["dense"] >= 0.8):
                self.rejected.append({"question": q, "reason": "out-of-scope question looks answerable from docs"})
                continue
            if kind != "must_refuse" and self._docs_answer(q, retriever):
                self.rejected.append({"question": q, "reason": "near-miss question is answered by the documents (verified quote)"})
                continue
            self.seen.append(q)
            cases.append({"type": "out_of_scope", "subtype": item.get("kind", "must_refuse"), "question": q,
                          "key_facts": [], "expected_sources": [], "expect_refusal": True})
            if len(cases) >= n:
                break
        for topic, q in list((self.req.get("unanswerable_examples") or {}).items())[:2]:
            if q and "{" not in q and not _dup(q, self.seen):  # concrete request the guard found unanswerable
                self.seen.append(q)
                cases.append({"type": "out_of_scope", "subtype": "partial_gap", "question": q, "key_facts": [],
                              "expected_sources": [], "expect_refusal": True, "topic": topic})
        for g in self.req.get("documented_gaps", [])[:2]:  # every flagged gap gets an explicit test
            q = f"Can you tell me about {g}?"
            cases.append({"type": "out_of_scope", "subtype": "documented_gap", "question": q, "key_facts": [],
                          "expected_sources": [], "expect_refusal": True})
        return cases

    def _docs_answer(self, q: str, retriever: Retriever) -> bool:
        """Same answerability check as the groundability guard: a 'must refuse' test is invalid
        if the documents demonstrably answer it (verbatim quote that is really in the excerpts)."""
        hits = retriever.search(q, top_k=3)
        evidence = "\n---\n".join(h["text"][:800] for h in hits)
        v = self.llm.json([{"role": "user", "content": load_prompt(
            "guard_topic", topic="(single question)", questions=f"1. {q}", evidence=evidence)}],
            stage="evalgen", default={"checks": []}, max_tokens=250)
        for c in (v or {}).get("checks", []):
            if isinstance(c, dict) and c.get("answerable") and c.get("quote") and contains_verbatim(evidence, str(c["quote"])):
                return True
        return False

    # ------------------------------------------------------------ tool cases (deterministic)
    def tool_cases(self, n: int) -> list[dict]:
        cases = []
        csv_docs = [d for d in self.docs if d.kind == "csv"]
        if not csv_docs:
            return cases
        d = csv_docs[0]
        rows = [dict(x.split(": ", 1) for x in line.split("; ") if ": " in x) for line in d.text.split("\n") if line]
        cols = d.columns or []
        idc = next((c for c in cols if len({r.get(c) for r in rows}) == len(rows)), cols[0] if cols else None)
        numc = [c for c in cols if all(_num(r.get(c)) is not None for r in rows[:20]) and c != idc]
        textc = max((c for c in cols if c not in numc and c != idc), key=lambda c: sum(len(str(r.get(c, ""))) for r in rows), default=None)
        price = next((c for c in numc if re.search(r"price|cost|rate|usd|inr|eur", c, re.I)), None)
        picks = self.rng.sample(rows, min(len(rows), n * 2))
        # Table lookups are valid tests whether or not csv_lookup is attached (rows are also
        # indexed for retrieval); expected_tool is only set when the tool exists.
        for r in picks[:max(1, n // 2)]:
            attr = price or (numc[0] if numc else None)
            if not attr or not idc:
                break
            q = f"What is the {attr.replace('_', ' ')} for item {r[idc]}" + (f" ({r[textc]})" if textc else "") + "?"
            cases.append({"type": "tool_lookup", "question": q, "key_facts": [r[attr]],
                          "expected_sources": [d.doc_id], "expect_refusal": False,
                          "expected_tool": "csv_lookup" if "csv_lookup" in self.tools else None})
        if "calculator" in self.tools and price and idc:
            for r in picks[n // 2: n // 2 + max(1, n - n // 2)]:
                qty = self.rng.choice([3, 4, 6, 8, 12])
                total = round(qty * _num(r[price]), 2)
                total_s = str(int(total)) if float(total).is_integer() else f"{total:.2f}"
                q = f"What would {qty} units of {r[idc]} cost in total at the catalogue {price.replace('_', ' ')}?"
                cases.append({"type": "tool_calculation", "question": q, "key_facts": [total_s],
                              "expected_sources": [d.doc_id], "expect_refusal": False, "expected_tool": "calculator",
                              "expected_answer": f"{qty} x {r[price]} = {total_s}"})
        return cases


def _strip_label(fact: str) -> str:
    """'unit_price_usd: 186.40' -> '186.40'. Table rows are rendered 'column: value'; the column
    label is not something a correct answer has to repeat (found by reading failing cases)."""
    m = re.match(r"^\s*[A-Za-z_][A-Za-z_ ]{1,30}:\s*(.*\w.*)$", fact)
    return m.group(1).strip() if m else fact


def _num(v):
    try:
        return float(str(v).replace(",", "").replace("$", ""))
    except (TypeError, ValueError):
        return None


def build_eval_set(gen: EvalGenerator, retriever: Retriever, n_answerable: int = 10, n_cross: int = 3,
                   n_ambiguous: int = 3, n_oos: int = 5, n_tool: int = 2, holdout_frac: float = 0.3,
                   min_cases: int = 20) -> dict:
    ans = gen.answerable(n_answerable)
    cross = gen.cross_doc(n_cross)
    amb = gen.ambiguous(ans, n_ambiguous)
    oos = gen.out_of_scope(n_oos, retriever)
    tools = gen.tool_cases(n_tool) if any(d.kind == "csv" for d in gen.docs) else []
    cases = ans + cross + amb + oos + tools
    if len(cases) < min_cases:  # top up with more answerable cases until the minimum is met
        cases += gen.answerable(n_answerable + (min_cases - len(cases)))[len(ans):]
    for i, c in enumerate(cases, 1):
        c["id"] = f"case_{i:02d}"
    # stratified dev / holdout split: the optimizer only ever sees dev failures
    rng = random.Random(99)
    by_type: dict[str, list] = {}
    for c in cases:
        by_type.setdefault(c["type"], []).append(c)
    for group in by_type.values():
        rng.shuffle(group)
        k = round(len(group) * holdout_frac) if len(group) >= 3 else 0
        for j, c in enumerate(group):
            c["split"] = "holdout" if j < k else "dev"
    counts = {t: len(v) for t, v in by_type.items()}
    return {"cases": cases, "counts": counts, "total": len(cases),
            "dev": sum(c["split"] == "dev" for c in cases), "holdout": sum(c["split"] == "holdout" for c in cases),
            "rejected_candidates": gen.rejected}
