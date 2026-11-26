"""Stage 6: critic-optimizer loop.

run evals -> classify every failure -> pick the dominant category -> apply ONE targeted
fix (config change or a single appended prompt rule, never a full regeneration) -> re-run
-> keep the change only if the dev score does not drop -> log everything. Max 3 iterations.
The optimizer only ever sees the DEV split; the holdout split is scored at baseline and
at the end to expose overfitting to the generated eval set.
"""
from __future__ import annotations

import copy
import json
import time
from collections import Counter

from .judge import Judge
from .llm import LLM, BudgetExceeded, load_prompt
from .runtime import Agent

CATEGORIES = ["retrieval_miss", "hallucination", "wrong_refusal", "prompt_defect"]
PRIORITY = {c: i for i, c in enumerate(CATEGORIES)}


# ------------------------------------------------------------------ evaluate
def run_eval(definition: dict, cases: list[dict], llm: LLM, judge: Judge, base_dir: str, log=print) -> list[dict]:
    """Answer every case first, then judge them all: consecutive agent calls share the same
    system-prompt prefix, which lets the inference server reuse its KV cache (~30% faster on CPU)."""
    agent = Agent(definition, llm, base_dir)
    traces = []
    for c in cases:
        t0 = time.time()
        try:
            trace = agent.answer(c["question"])
        except BudgetExceeded:
            raise
        except Exception as e:  # a crash is a failure we report, not a reason to stop the factory
            trace = {"question": c["question"], "answer": "", "refused": False, "retrieved": [], "tool_calls": [],
                     "contract_violations": [f"runtime error: {e}"]}
        trace["latency_s"] = round(time.time() - t0, 1)
        traces.append(trace)
    results = []
    for c, trace in zip(cases, traces):
        res = judge.score(c, trace)
        res["category"] = None if res["passed"] else classify(c, res, agent)
        res["latency_s"] = trace["latency_s"]
        results.append(res)
        log(f"    {c['id']} [{c['type']}] {'PASS' if res['passed'] else 'FAIL:' + str(res['category'])}")
    return results


def summarize(results: list[dict]) -> dict:
    n = len(results)
    by_type: dict[str, list] = {}
    for r in results:
        by_type.setdefault(r["type"], []).append(r["passed"])
    answered = [r for r in results if r.get("fact_recall") is not None]
    return {
        "cases": n,
        "passed": sum(r["passed"] for r in results),
        "pass_rate": round(sum(r["passed"] for r in results) / max(1, n), 3),
        "by_type": {t: f"{sum(v)}/{len(v)}" for t, v in by_type.items()},
        "failure_categories": dict(Counter(r["category"] for r in results if not r["passed"])),
        "retrieval_hit_rate": round(sum(r["retrieval_hit"] for r in results) / max(1, n), 3),
        "grounded_rate": round(sum(bool(r.get("grounded")) for r in results) / max(1, n), 3),
        "mean_fact_recall": round(sum(r["fact_recall"] for r in answered) / max(1, len(answered)), 3),
        "refusal_accuracy": round(sum(bool(r.get("refusal_correct")) for r in results) / max(1, n), 3),
        "contract_violations": sum(1 for r in results if r.get("contract_violations")),
    }


# ------------------------------------------------------------------ critic
def classify(case: dict, res: dict, agent: Agent) -> str:
    """Rule-based failure taxonomy (deterministic, auditable)."""
    if case["expect_refusal"]:
        res["diagnosis"] = "answered a question it must refuse (under-refusal)"
        res["refusal_direction"] = "under"
        top = agent.retriever.search(case["question"], top_k=1)
        if case.get("subtype") != "must_refuse":
            if top and top[0]["dense"] >= 0.72:
                res["suspect_test"] = f"documents contain a closely related passage ({top[0]['chunk_id']}); refusal may be the wrong expectation"
            elif res.get("citations") and res.get("grounded") and not res.get("contract_violations"):
                res["suspect_test"] = ("agent gave a cited answer with no unsupported numbers to a 'near-miss' question; "
                                       "the documents may actually answer it; needs human review")
        return "wrong_refusal"
    if res["refused"]:
        if not res["retrieval_hit"]:
            res["diagnosis"] = "refused because the expected source was never retrieved"
            _rank(case, res, agent)
            return "retrieval_miss"
        res["diagnosis"] = "refused although the expected source was in context (over-refusal)"
        res["refusal_direction"] = "over"
        return "wrong_refusal"
    if not res.get("grounded", True):
        res["diagnosis"] = ("stated facts not in the sources: " +
                            ", ".join((res.get("unsupported_numbers") or []) + (res.get("unsupported_claims") or []))[:300])
        return "hallucination"
    if not res["retrieval_hit"]:
        res["diagnosis"] = "expected source document was not retrieved"
        _rank(case, res, agent)
        return "retrieval_miss"
    if not res.get("tool_ok", True):
        res["diagnosis"] = f"did not use the needed tool ({case.get('expected_tool')})"
        return "prompt_defect"
    missing = [f["fact"] for f in res.get("facts", []) if not f["present"]]
    res["diagnosis"] = "source retrieved but answer missed: " + "; ".join(missing)[:300]
    return "prompt_defect"


def _rank(case, res, agent):
    ranks = [agent.retriever.rank_of(case["question"], d, depth=20) for d in case.get("expected_sources", [])]
    res["expected_source_rank@20"] = ranks
    if all(r is None for r in ranks):
        res["suspect_test"] = "expected source not in top-20 for any config; question may be poorly grounded"


# ------------------------------------------------------------------ fixes
FALLBACK_RULES = {
    "hallucination": "Only state numbers, dates, names and conditions that appear in the CONTEXT or TOOL RESULTS. "
                     "If a detail is missing, say it is not in the documents.",
    "over": "If any CONTEXT passage addresses the question, answer from it (even partially) instead of refusing. "
            "Refuse only when no passage is relevant.",
    "under": "Before answering, check the question is within scope. If it asks about anything outside the listed "
             "topics or the documents, set refused to true and escalate.",
    "prompt_defect": "Start with a direct answer containing the exact figure, period, code or condition from the "
                     "context, then add at most two sentences of detail.",
}


def candidate_fixes(category: str, failures: list[dict], d: dict) -> list[dict]:
    r = d["retrieval"]
    fixes = []
    if category == "retrieval_miss":
        ranks = [x for f in failures for x in (f.get("expected_source_rank@20") or []) if x]
        near = ranks and sorted(ranks)[len(ranks) // 2] <= r["top_k"] + 4
        if near and r["top_k"] < 8:
            fixes.append({"kind": "config", "id": "raise_top_k", "path": "retrieval.top_k", "value": min(8, r["top_k"] + 2),
                          "why": f"expected sources rank just below top_k={r['top_k']} (ranks {ranks})"})
        if not r.get("query_expansion"):
            fixes.append({"kind": "config", "id": "query_expansion", "path": "retrieval.query_expansion", "value": True,
                          "why": "user wording differs from document wording; expand query with formal terms"})
        if r["chunk_words"] > 90:
            fixes.append({"kind": "config", "id": "smaller_chunks", "path": "retrieval.chunk_words",
                          "value": max(80, int(r["chunk_words"] * 0.7)), "why": "facts diluted inside long chunks"})
        if r["top_k"] < 8 and not near:
            fixes.append({"kind": "config", "id": "raise_top_k", "path": "retrieval.top_k", "value": min(8, r["top_k"] + 2),
                          "why": "broaden recall"})
        if r["mode"] != "hybrid":
            fixes.append({"kind": "config", "id": "hybrid", "path": "retrieval.mode", "value": "hybrid",
                          "why": "add dense retrieval for paraphrased queries"})
    elif category == "wrong_refusal":
        dirs = Counter(f.get("refusal_direction") for f in failures)
        direction = dirs.most_common(1)[0][0] or "over"
        if direction == "over" and r.get("min_coverage_gate", 0) > 0:
            fixes.append({"kind": "config", "id": "lower_gate", "path": "retrieval.min_coverage_gate",
                          "value": round(r["min_coverage_gate"] / 2, 2), "why": "coverage gate refusing answerable questions"})
        fixes.append({"kind": "prompt", "id": f"rule_{direction}_refusal", "category": category, "direction": direction,
                      "why": f"{dirs[direction]} {direction}-refusals"})
        if direction == "under" and not r.get("min_coverage_gate") and not d.get("tools"):
            fixes.append({"kind": "config", "id": "coverage_gate", "path": "retrieval.min_coverage_gate", "value": 0.2,
                          "why": "deterministically refuse when retrieval finds almost nothing relevant"})
    elif category == "hallucination":
        fixes.append({"kind": "prompt", "id": "rule_grounding", "category": category, "why": "unsupported facts in answers"})
        if d["generation"].get("temperature", 0.1) > 0:
            fixes.append({"kind": "config", "id": "temperature_0", "path": "generation.temperature", "value": 0.0,
                          "why": "reduce sampling variance"})
    else:
        fixes.append({"kind": "prompt", "id": "rule_answer_shape", "category": category, "why": "answers miss key facts"})
        if d["retrieval"]["top_k"] > 3:
            fixes.append({"kind": "config", "id": "fewer_passages", "path": "retrieval.top_k",
                          "value": d["retrieval"]["top_k"] - 1, "why": "less distracting context for a small model"})
    return fixes


def apply_fix(llm: LLM, d: dict, fix: dict, failures: list[dict]) -> tuple[dict, str]:
    new = copy.deepcopy(d)
    if fix["kind"] == "config":
        sect, key = fix["path"].split(".")
        old = new[sect].get(key)
        new[sect][key] = fix["value"]
        return new, f"{fix['path']}: {old} -> {fix['value']}"
    examples = "\n".join(
        f"- Q: {f['question']}\n  A: {f['answer'][:300]}\n  Problem: {f.get('diagnosis', '')}" for f in failures[:3])
    data = llm.json([{"role": "user", "content": load_prompt(
        "critic_patch", prompt=d["system_prompt"], category=fix["category"], examples=examples)}],
        stage="optimizer", default={}, required=["rule"], max_tokens=200)
    rule = str((data or {}).get("rule", "")).strip().strip(".…").strip()
    source = "llm_critic"
    if not rule or len(rule.split()) > 60 or any(f["question"][:40].lower() in rule.lower() for f in failures):
        rule = FALLBACK_RULES.get(fix.get("direction") or fix["category"], FALLBACK_RULES["prompt_defect"])
        source = "fallback_rule"
    new["system_prompt"] = d["system_prompt"].rstrip() + "\n- " + rule.lstrip("- ")
    return new, f"appended prompt rule ({source}): \"{rule}\""


# ------------------------------------------------------------------ loop
def optimize(llm: LLM, judge: Judge, definition: dict, dev: list[dict], base_dir: str, max_iters: int = 3,
             min_gain: float = 0.0, time_budget_s: float | None = None, log=print) -> dict:
    t_start = time.time()
    log("  baseline dev run")
    best = copy.deepcopy(definition)
    best_res = run_eval(best, dev, llm, judge, base_dir, log)
    best_sum = summarize(best_res)
    history = [{"iteration": 0, "change": "baseline (generated definition)", "dev": best_sum,
                "tokens_used": llm.usage.total_tokens}]
    tried: set[str] = set()
    stall = 0
    stop_reason = f"reached max {max_iters} iterations"
    for it in range(1, max_iters + 1):
        all_failures = [r for r in best_res if not r["passed"]]
        # failures on tests we suspect are defective are reported, never optimized against:
        # "fixing" the agent to satisfy a wrong test makes the product worse while the score improves
        failures = [r for r in all_failures if not r.get("suspect_test")]
        if not all_failures:
            stop_reason = "all dev cases pass"
            break
        if not failures:
            stop_reason = "remaining dev failures are all suspect tests (not optimized against)"
            break
        if time_budget_s and time.time() - t_start > time_budget_s:
            stop_reason = "time budget exhausted"
            break
        counts = Counter(f["category"] for f in failures)
        ordered = sorted(counts, key=lambda c: (-counts[c], PRIORITY.get(c, 9)))
        fix, target = None, None
        for cat in ordered:
            cat_fails = [f for f in failures if f["category"] == cat]
            for cand in candidate_fixes(cat, cat_fails, best):
                if cand["id"] not in tried:
                    fix, target = cand, cat
                    break
            if fix:
                break
        if not fix:
            stop_reason = "no untried targeted fix left"
            break
        tried.add(fix["id"])
        targeted = [f for f in failures if f["category"] == target]
        before_tokens = llm.usage.total_tokens
        try:
            cand_def, change = apply_fix(llm, best, fix, targeted)
            log(f"  iteration {it}: [{target}] {change}")
            cand_res = run_eval(cand_def, dev, llm, judge, base_dir, log)
        except BudgetExceeded:
            stop_reason = "token budget exhausted"
            break
        cand_sum = summarize(cand_res)
        prev_pass = {r["id"] for r in best_res if r["passed"]}
        new_pass = {r["id"] for r in cand_res if r["passed"]}
        gain = cand_sum["pass_rate"] - best_sum["pass_rate"]
        # strictly better, or equal score that fixes something WITHOUT breaking anything (no silent trades)
        accepted = gain > min_gain or (gain == min_gain and new_pass > prev_pass)
        entry = {
            "iteration": it, "target_category": target, "fix_id": fix["id"], "change": change, "why": fix["why"],
            "addressed_cases": [f["id"] for f in targeted],
            "fixed_cases": sorted(new_pass - prev_pass), "newly_broken_cases": sorted(prev_pass - new_pass),
            "score_before": best_sum["pass_rate"], "score_after": cand_sum["pass_rate"],
            "decision": "accepted" if accepted else "reverted (no improvement on dev)",
            "dev": cand_sum, "tokens_used": llm.usage.total_tokens - before_tokens,
        }
        history.append(entry)
        log(f"  -> dev {best_sum['pass_rate']:.2f} -> {cand_sum['pass_rate']:.2f}: {entry['decision']}")
        if accepted:
            cand_def["changelog"] = best.get("changelog", []) + [
                {"iteration": it, "category": target, "change": change, "why": fix["why"],
                 "score_before": best_sum["pass_rate"], "score_after": cand_sum["pass_rate"]}]
            best, best_res, best_sum = cand_def, cand_res, cand_sum
            stall = 0
        else:
            stall += 1
        # budget enforcement: stop when iterations stop paying for themselves
        if stall >= 2:
            stop_reason = "early stop: two consecutive iterations without improvement"
            break
    return {"definition": best, "dev_results": best_res, "dev_summary": best_sum, "history": history,
            "stop_reason": stop_reason}
