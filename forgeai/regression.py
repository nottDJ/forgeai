"""Regression mode: documents changed -> regenerate the agent from the SAME approved
requirements, re-run the OLD eval set, and report what broke (and whether the break is
the agent's fault or because the document no longer says the old fact)."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

from . import generator, intake
from .docs import load_folder, chunk_documents
from .judge import Judge
from .llm import LLM
from .optimizer import run_eval, summarize
from .retrieval import Retriever
from .textutil import contains_verbatim


def regress(run_dir: str, new_docs: str, log=print):
    run = Path(run_dir)
    req = yaml.safe_load((run / "01_requirements.yaml").read_text())
    old_def = yaml.safe_load((run / "agent_definition.yaml").read_text())
    cases = json.loads((run / "03_evalset.json").read_text())["cases"]
    old = {r["id"]: r for r in json.loads((run / "06_case_results.json").read_text())["final"]}
    llm = LLM()
    docs = load_folder(new_docs)
    guard = intake.groundability_guard(llm, req, Retriever(chunk_documents(docs, 160, 30)))
    req2 = intake.apply_guard(req, guard)
    tools = generator.select_tools(llm, req2, docs)
    new_def = generator.build_definition(req2, docs, str(Path(new_docs).resolve()), tools,
                                         generator.draft_system_prompt(llm, req2, [t["name"] for t in tools if t["attach"]], "A_rules"),
                                         "A_rules")
    # carry over the accepted optimizer fixes (retrieval + appended rules) so we test the docs change, not a new prompt
    new_def["retrieval"] = old_def["retrieval"]
    added = [c["change"] for c in old_def.get("changelog", []) if c["change"].startswith("appended prompt rule")]
    for ch in added:
        new_def["system_prompt"] += "\n- " + ch.split(": ", 1)[1].strip('"')
    all_text = "\n".join(d.text for d in docs)
    res = run_eval(new_def, cases, llm, Judge(llm), str(run), log)
    rows = []
    for r in res:
        c = next(x for x in cases if x["id"] == r["id"])
        was = old.get(r["id"], {}).get("passed")
        stale = [f for f in c.get("key_facts", []) if not contains_verbatim(all_text, f)]
        status = ("still passing" if was and r["passed"] else "BROKE" if was and not r["passed"]
                  else "now passing" if r["passed"] else "still failing")
        rows.append({"id": r["id"], "question": c["question"], "status": status,
                     "stale_expected_facts": stale, "category": r.get("category"),
                     "cause": "document changed (expected fact no longer present)" if stale and status == "BROKE"
                     else ("agent regression" if status == "BROKE" else "")})
    out = run / "regression"
    out.mkdir(exist_ok=True)
    (out / "agent_definition.yaml").write_text(yaml.safe_dump(new_def, sort_keys=False))
    (out / "regression_results.json").write_text(json.dumps({"summary": summarize(res), "cases": rows,
                                                             "guard": guard}, indent=2))
    lines = ["# Regression report\n", f"New docs: `{new_docs}` · pass rate {summarize(res)['pass_rate']:.0%}\n",
             "| case | status | cause | stale facts |", "|---|---|---|---|"]
    for x in rows:
        if x["status"] != "still passing":
            lines.append(f"| {x['id']} | {x['status']} | {x['cause'] or x['category'] or ''} | {', '.join(x['stale_expected_facts'])} |")
    (out / "REGRESSION.md").write_text("\n".join(lines))
    log(f"regression report -> {out / 'REGRESSION.md'}")
