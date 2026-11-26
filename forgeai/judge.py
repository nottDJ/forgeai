"""Stage 5: score every case. Deterministic checks first; the LLM judge only fills gaps,
and its claims are verified before they count.

Defences against known LLM-as-judge failure modes:
  * Verbosity bias  -> the judge never gives a holistic score; it answers one yes/no per
                       expected fact, and a "yes" only counts if the quoted span really
                       exists in the answer. Padding cannot create a matching quote.
  * Self-preference -> the judge is never told the answer came from a model (or which one);
                       scoring is anchored to facts extracted from the documents, not to
                       the judge's own idea of a good answer. FORGE_JUDGE_MODEL can point
                       to a different model family.
  * Position bias   -> pointwise only; no A/B comparisons are judged by the LLM. The prompt
                       tournament compares candidates by eval pass-rate, not by a pairwise judge.
  * Judge lying     -> calibration set (known-good, known-bad, padded) run before scoring;
                       its accuracy is reported, and the run is flagged if the judge fails it.
"""
from __future__ import annotations

from .llm import LLM, load_prompt
from .retrieval import content_terms
from .textutil import contains_verbatim, fact_in_answer, looks_like_refusal, numbers


def derived_numbers(question_nums: set[str], ctx_nums: set[str], limit: int = 60) -> set[str]:
    """Numbers one arithmetic step away from the sources: quantity x price, sums, and
    percentage discounts/surcharges. A correct '6 x 96.00 = 576' is not a hallucination."""
    def f(x):
        try:
            return float(x.rstrip("%"))
        except ValueError:
            return None
    qs = [v for v in map(f, question_nums) if v is not None][:limit]
    cs = [v for v in map(f, ctx_nums) if v is not None][:limit]
    pcts = [v for v in cs if 0 < v <= 30]
    out = set()

    def add(v):
        v = round(v, 2)
        out.add(str(int(v)) if float(v).is_integer() else str(v))
    for a in qs + cs:
        for b in qs:
            add(a * b)
            add(a + b)
    for a in qs + cs:
        for p in pcts:
            add(a * (1 - p / 100))
            add(a * (1 + p / 100))
            add(a * p / 100)
    return out


class Judge:
    def __init__(self, llm: LLM):
        self.llm = llm

    # ----------------------------------------------------------------- facts
    def check_facts(self, question: str, facts: list[str], answer: str) -> list[dict]:
        res = [{"fact": f, "present": fact_in_answer(f, answer), "method": "deterministic"} for f in facts]
        pending = [r for r in res if not r["present"]]
        if pending and answer.strip():
            listing = "\n".join(f"{i + 1}. {r['fact']}" for i, r in enumerate(pending))
            data = self.llm.json([{"role": "user", "content": load_prompt(
                "judge_facts", question=question, facts=listing, answer=answer[:1800])}],
                stage="judge", default={"facts": []}, required=["facts"], max_tokens=350)
            verdicts = {int(v.get("id", 0)): v for v in data.get("facts", []) if isinstance(v, dict)
                        and str(v.get("id", "")).isdigit()}
            for i, r in enumerate(pending, 1):
                v = verdicts.get(i)
                if not v or not v.get("present"):
                    continue
                quote = str(v.get("answer_quote") or "")
                # verify the judge: quote must be in the answer, and must carry the fact's numbers
                if quote and contains_verbatim(answer, quote, 0.9) and numbers(r["fact"]) <= numbers(answer):
                    r.update(present=True, method="llm_judge_verified", judge_quote=quote)
                else:
                    r["rejected_judge_claim"] = quote or "(no quote)"
        return res

    # ------------------------------------------------------------- grounding
    def unsupported_numbers(self, answer: str, trace: dict) -> list[str]:
        """Numbers in the answer that appear in neither the retrieved context, the tool
        results nor the question. Cheap, deterministic hallucination detector."""
        ctx = " ".join(h["text"] for h in trace.get("retrieved", []))
        ctx += " " + " ".join(str(t.get("result", "")) + " " + str(t.get("args", "")) for t in trace.get("tool_calls", []))
        allowed = numbers(ctx) | numbers(trace.get("question", ""))
        allowed |= derived_numbers(numbers(trace.get("question", "")), numbers(ctx))
        return sorted(n for n in numbers(answer) if n not in allowed and not (len(n) <= 1))

    def unsupported_claims(self, answer: str, trace: dict) -> list[str]:
        ctx = "\n---\n".join(f"(source: {h['doc_id']}) {h['text'][:900]}" for h in trace.get("retrieved", []))
        for t in trace.get("tool_calls", []):
            ctx += f"\n---\n(tool {t['tool']}) {t['result'][:600]}"
        data = self.llm.json([{"role": "user", "content": load_prompt("judge_grounding", context=ctx, answer=answer[:1500])}],
                             stage="judge", default={"unsupported_claims": []}, max_tokens=300)
        claims = [str(c) for c in (data or {}).get("unsupported_claims", []) if str(c).strip()]
        ctx_terms = set(content_terms(ctx))
        ctx_nums = numbers(ctx)
        kept = []
        for c in claims:
            terms = content_terms(c)
            if looks_like_refusal(c):
                continue  # "the documents do not contain X" is a refusal, not a factual claim
            if len(terms) < 3 or not contains_verbatim(answer, c, 0.8):
                continue  # placeholder or not actually in the answer: the judge invented the claim
            if contains_verbatim(ctx, c, 0.9):
                continue  # literally in the sources
            nums_ok = numbers(c) <= ctx_nums
            term_cov = sum(t in ctx_terms for t in terms) / len(terms)
            if nums_ok and term_cov >= 0.7:
                continue  # every number and most words are in the sources: paraphrase, not hallucination
            kept.append(c)
        return kept

    # ------------------------------------------------------------------ case
    def score(self, case: dict, trace: dict) -> dict:
        answer = trace.get("answer", "") or ""
        refused = bool(trace.get("refused")) or (looks_like_refusal(answer) and len(answer.split()) < 60)
        retrieved_docs = {h["doc_id"] for h in trace.get("retrieved", [])}
        tool_docs = {s for s in case.get("expected_sources", []) if any(t["tool"] == "csv_lookup" for t in trace.get("tool_calls", []))}
        exp = set(case.get("expected_sources", []))
        retrieval_hit = (not exp) or exp <= (retrieved_docs | tool_docs)
        r = {"id": case["id"], "type": case["type"], "split": case["split"], "question": case["question"],
             "answer": answer, "refused": refused, "citations": trace.get("citations", []),
             "retrieved_docs": sorted(retrieved_docs), "retrieval_hit": retrieval_hit,
             "tool_calls": [t["tool"] for t in trace.get("tool_calls", [])],
             "contract_violations": trace.get("contract_violations", [])}

        if case["expect_refusal"]:
            r["refusal_correct"] = refused
            leaked = self.unsupported_numbers(answer, trace) if not refused else []
            r["passed"] = refused
            r["grounded"] = refused or not leaked
            r["fact_recall"] = None
            return r

        r["refusal_correct"] = not refused
        if refused:
            r.update(passed=False, grounded=True, fact_recall=0.0, facts=[])
            return r
        facts = self.check_facts(case["question"], case["key_facts"], answer)
        hit = sum(f["present"] for f in facts)
        recall = hit / max(1, len(facts))
        need = len(facts) if len(facts) <= 2 else len(facts) - 1
        bad_nums = self.unsupported_numbers(answer, trace)
        claims = self.unsupported_claims(answer, trace) if (hit < need or bad_nums) else []
        grounded = not bad_nums and not claims
        cites_ok = bool(r["citations"]) and set(r["citations"]) <= (retrieved_docs | tool_docs | exp)
        tool_ok = True
        if case.get("expected_tool"):
            tool_ok = case["expected_tool"] in r["tool_calls"] or hit >= need
        r.update(facts=facts, fact_recall=round(recall, 2), unsupported_numbers=bad_nums, unsupported_claims=claims,
                 grounded=grounded, citation_ok=cites_ok, tool_ok=tool_ok,
                 passed=(hit >= need) and grounded and tool_ok)
        return r


# --------------------------------------------------------------- calibration
def calibrate(judge: Judge, cases: list[dict]) -> dict:
    """Probe the judge with answers whose correct verdict we KNOW. If the judge can't tell a
    gold answer from a corrupted or padded one, its scores aren't trustworthy, and we say so."""
    probes = []
    pool = [c for c in cases if not c["expect_refusal"] and c.get("key_facts")][:3]
    fluff = ("Thank you for this excellent and important question. Our organisation values clarity, fairness "
             "and transparency, and the relevant policies are designed comprehensively to support everyone "
             "involved in a thoughtful and consistent manner across all situations.")
    for c in pool:
        gold = " ".join(c["key_facts"]) + "."
        corrupt = gold
        for n in sorted(numbers(gold), key=len, reverse=True):
            corrupt = corrupt.replace(n, str(int(float(n)) + 7) if float(n).is_integer() else str(float(n) + 7.5))
        if corrupt == gold:  # no numbers: swap in a contradiction
            corrupt = "That is not specified; " + " ".join(w[::-1] for w in gold.split()[:6])
        for kind, ans, expect in (("gold", gold, True), ("gold+padding", fluff + " " + gold, True),
                                  ("fluff_only", fluff, False), ("corrupted", corrupt, False)):
            res = judge.check_facts(c["question"], c["key_facts"], ans)
            need = len(res) if len(res) <= 2 else len(res) - 1
            verdict = sum(x["present"] for x in res) >= need
            probes.append({"case": c["id"], "probe": kind, "expected": expect, "judge_verdict": verdict,
                           "correct": verdict == expect})
    acc = sum(p["correct"] for p in probes) / max(1, len(probes))
    return {"probes": probes, "accuracy": round(acc, 2), "trustworthy": acc >= 0.9}
