"""End-to-end factory orchestration. Every stage writes its artifact to the run folder."""
from __future__ import annotations

import datetime as dt
import json
import os
import random
import time
from pathlib import Path

import yaml

from . import generator, intake
from .docs import chunk_documents, inventory, load_folder
from .evalgen import EvalGenerator, build_eval_set
from .judge import Judge, calibrate
from .llm import LLM
from .optimizer import optimize, run_eval, summarize
from .report import write_report
from .retrieval import Retriever


def _dump(path: Path, obj):
    if path.suffix in (".yaml", ".yml"):
        path.write_text(yaml.safe_dump(obj, sort_keys=False, allow_unicode=True, width=110))
    else:
        path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def run_factory(brief: str, doc_folder: str, out_dir: str, *, mode: str = "unattended", answers: list[str] | None = None,
                max_iters: int = 3, tournament: bool = False, token_budget: int | None = None,
                time_budget_min: float | None = None, force: bool = False, quick: bool = False, log=print) -> dict:
    t0 = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    llm = LLM(token_budget=token_budget)
    judge_llm = LLM(model=os.getenv("FORGE_JUDGE_MODEL") or None, base_url=os.getenv("FORGE_JUDGE_BASE_URL") or None)
    judge_llm.usage = llm.usage  # one budget for the whole run
    judge = Judge(judge_llm)
    state: dict = {"model": f"{llm.model} @ {llm.base_url}", "started": dt.datetime.now().isoformat(timespec="seconds")}
    (out / "brief.txt").write_text(brief.strip() + "\n")

    # 1. intake -------------------------------------------------------------
    log("[1/7] intake: reading documents and interviewing requester")
    docs = load_folder(doc_folder)
    if not docs:
        raise SystemExit(f"No supported documents in {doc_folder}")
    inv = inventory(docs)
    _dump(out / "00_inventory.json", inv)
    questions = intake.generate_questions(llm, brief, inv)
    if mode == "interactive":
        answer_fn = intake.cli_answer_fn
    elif isinstance(answers, dict) and answers.get("requester_notes"):
        answer_fn = intake.notes_answer_fn(llm, answers["requester_notes"])
    elif isinstance(answers, list):
        answer_fn = intake.file_answer_fn(answers)
    else:
        answer_fn = intake.unattended_answer_fn
    qa = intake.ask(questions, answer_fn)
    req = intake.build_requirements(llm, brief, inv, qa)

    # 2. groundability guard -------------------------------------------------
    log("[2/7] groundability guard: can the documents support every must-answer topic?")
    base_chunks = chunk_documents(docs, 160, 30)
    guard = intake.groundability_guard(llm, req, Retriever(base_chunks))
    _dump(out / "01_groundability.json", guard)
    for t in guard["topics"]:
        log(f"    {t['verdict']:>11}  {t['topic']}")
    if guard["blocking"] and not force:
        _dump(out / "01_requirements.yaml", intake.apply_guard(req, guard))
        raise intake.GroundabilityError(
            f"{guard['unsupported_ratio']:.0%} of requested topics are not supported by the documents: {guard['gaps']}. "
            "Refusing to generate an agent that would hallucinate the gap. Add documents or narrow the brief (or --force).")
    req = intake.apply_guard(req, guard)
    req_path = out / "01_requirements.yaml"
    _dump(req_path, req)
    req, state["checkpoint"] = intake.human_checkpoint(req_path, interactive=(mode == "interactive"))
    _dump(req_path, req)

    # 3. agent generator -------------------------------------------------------
    log("[3/7] generator: tools, retrieval config, system prompt, output contract")
    tool_decisions = generator.select_tools(llm, req, docs)
    tools = [t["name"] for t in tool_decisions if t["attach"]]
    log(f"    tools attached: {tools or 'none'}")
    styles = list(generator.PROMPT_STYLES) if tournament else ["A_rules"]
    prompts = {s: generator.draft_system_prompt(llm, req, tools, s) for s in styles}
    rel_folder = os.path.relpath(Path(doc_folder).resolve(), out.resolve())
    definition = generator.build_definition(req, docs, rel_folder, tool_decisions, prompts[styles[0]], styles[0])

    # 4. eval generator ----------------------------------------------------------
    log("[4/7] eval generator: building test cases from the documents")
    chunks = chunk_documents(docs, definition["retrieval"]["chunk_words"], definition["retrieval"]["chunk_overlap"])
    eg = EvalGenerator(llm, req, docs, chunks, tools)
    sizes = dict(n_answerable=4, n_cross=1, n_ambiguous=1, n_oos=2, n_tool=2, min_cases=8) if quick else {}
    evalset = build_eval_set(eg, Retriever(chunks), **sizes)
    _dump(out / "03_evalset.json", evalset)
    log(f"    {evalset['total']} cases {evalset['counts']} | rejected {len(evalset['rejected_candidates'])}")
    cases = evalset["cases"]
    dev = [c for c in cases if c["split"] == "dev"]
    hold = [c for c in cases if c["split"] == "holdout"]

    # 5. judge calibration ---------------------------------------------------------
    log("[5/7] judge calibration")
    state["calibration"] = calibrate(judge, dev)
    log(f"    judge accuracy on known-verdict probes: {state['calibration']['accuracy']:.0%}")

    # optional prompt tournament on a dev subset -------------------------------------
    if tournament:
        log("[5b] prompt tournament")
        # tournament subset favours the cases that discriminate between prompts
        rng = random.Random(5)
        hard = [c for c in dev if c["type"] in ("ambiguous_phrasing", "cross_document", "tool_calculation", "tool_lookup")
                or c.get("subtype") == "near_miss"]
        easy = [c for c in dev if c not in hard]
        subset = hard[:6] + rng.sample(easy, min(len(easy), 9 - min(6, len(hard))))
        cands = []
        for s in styles:
            d = dict(definition, system_prompt=prompts[s], prompt_style=s)
            res = run_eval(d, subset, llm, judge, str(out), log)
            sm = summarize(res)
            cands.append({"style": s, "pass_rate": sm["pass_rate"], "passed": sm["passed"], "cases": sm["cases"],
                          "prompt_words": len(prompts[s].split()), "chosen": False})
        best = max(cands, key=lambda c: (c["pass_rate"], -c["prompt_words"]))
        best["chosen"] = True
        definition["system_prompt"], definition["prompt_style"] = prompts[best["style"]], best["style"]
        state["tournament"] = {"candidates": cands, "subset_ids": [c["id"] for c in subset],
                               "note": "Winner = highest pass rate on the subset (ties -> shorter prompt). Scored with the "
                                       "same pointwise judge, so there is no pairwise position bias."}
        (out / "02_prompt_candidates.json").write_text(json.dumps(prompts, indent=2))
    _dump(out / "02_agent_definition.v0.yaml", definition)

    # 6. critic-optimizer loop + holdout -----------------------------------------------
    log("[6/7] critic-optimizer loop (dev split only)")
    log("  holdout baseline")
    hold_base = run_eval(definition, hold, llm, judge, str(out), log) if hold else []
    opt = optimize(llm, judge, definition, dev, str(out), max_iters=max_iters,
                   time_budget_s=time_budget_min * 60 if time_budget_min else None, log=log)
    log("  holdout final")
    hold_final = run_eval(opt["definition"], hold, llm, judge, str(out), log) if hold else []

    # 7. reporting -----------------------------------------------------------------------
    log("[7/7] writing report")
    final_def = opt["definition"]
    _dump(out / "agent_definition.yaml", final_def)
    final_results = opt["dev_results"] + hold_final
    state.update(requirements=req, guard=guard, evalset=evalset, optimization=opt,
                 holdout_baseline=summarize(hold_base), holdout_final=summarize(hold_final),
                 final_all=summarize(final_results), final_results=final_results,
                 usage=llm.usage.to_dict(), wall_s=time.time() - t0)
    _dump(out / "04_iteration_log.json", opt["history"])
    scorecard = {"model": state["model"], "iterations": [{"iteration": h["iteration"], **h["dev"]} for h in opt["history"]],
                 "dev_final": opt["dev_summary"],  # the shipped agent's dev score (iterations[-1] may be a reverted attempt)
                 "holdout_baseline": state["holdout_baseline"], "holdout_final": state["holdout_final"],
                 "final_all": state["final_all"], "judge_calibration": state["calibration"]["accuracy"],
                 "stop_reason": opt["stop_reason"], "usage": state["usage"]}
    _dump(out / "05_scorecard.json", scorecard)
    _dump(out / "06_case_results.json", {"baseline_holdout": hold_base, "final": final_results})
    keep = {k: state[k] for k in ("model", "started", "checkpoint", "calibration", "tournament", "wall_s") if k in state}
    _dump(out / "07_run_meta.json", keep)
    (out / "REPORT.md").write_text(write_report(state))
    log(f"done in {state['wall_s'] / 60:.1f} min -> {out / 'REPORT.md'}")
    return state
