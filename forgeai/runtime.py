"""Generic agent runtime: loads ANY ForgeAI definition and answers questions.

Pipeline per question: (optional query expansion) -> retrieve -> (optional coverage gate)
-> (optional tool plan + execution) -> answer under the output contract -> contract validation.
Returns a full trace so the judge and critic can see exactly what happened.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from .docs import chunk_documents, load_folder
from .llm import LLM, load_prompt, parse_json
from .retrieval import Retriever
from .textutil import looks_like_refusal
from .tools import REGISTRY, CsvTables, run_tool


def load_definition(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text())


class Agent:
    def __init__(self, definition: dict, llm: LLM, base_dir: str | Path = "."):
        self.d = definition
        self.llm = llm
        folder = Path(definition["knowledge"]["doc_folder"])
        if not folder.is_absolute():
            folder = (Path(base_dir) / folder).resolve()
        self.folder = folder
        self.docs = load_folder(folder)
        r = definition["retrieval"]
        self.chunks = chunk_documents(self.docs, r["chunk_words"], r["chunk_overlap"])
        self.retriever = Retriever(self.chunks, mode=r["mode"])
        self.csv = CsvTables(folder) if "csv_lookup" in definition.get("tools", []) else None

    # ------------------------------------------------------------------
    def system_message(self) -> str:
        c = self.d["output_contract"]
        schema = json.dumps(c["schema"], indent=1)
        return (self.d["system_prompt"].strip() + "\n\nOUTPUT CONTRACT:\n" + "\n".join("- " + x for x in c["rules"])
                + f"\nJSON keys:\n{schema}")

    def expand_query(self, q: str) -> list[str]:
        data = self.llm.json([{"role": "user", "content":
                               "Rewrite this question as 2 short search queries using the formal terms a policy or "
                               "catalogue document would use. Return JSON {\"queries\": [\"...\", \"...\"]}.\n"
                               f"QUESTION: {q}"}], stage="agent", default={"queries": []}, max_tokens=120)
        return [str(x) for x in (data or {}).get("queries", [])][:2]

    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        r = self.d["retrieval"]
        extra = self.expand_query(question) if r.get("query_expansion") else []
        hits = self.retriever.search(question, top_k=r["top_k"], extra_queries=extra)
        trace = {"question": question, "expanded_queries": extra, "retrieved": hits, "tool_calls": [],
                 "contract_violations": []}

        gate = r.get("min_coverage_gate", 0.0) or 0.0
        if gate and (not hits or max(h["coverage"] for h in hits) < gate) and not self.d.get("tools"):
            trace.update(answer=("I can't find this in the documents I have, so I can't answer it reliably. "
                                 f"Please contact {self.d['scope_guard']['escalation']}."),
                         citations=[], refused=True, confidence="low", gated=True)
            return trace

        context = "\n\n".join(f"[{i + 1}] (source: {h['doc_id']})\n{h['text']}" for i, h in enumerate(hits))
        tool_results = ""
        if self.d.get("tools"):
            tool_results = self._run_tools(question, context, trace)

        user = (f"CONTEXT:\n{context or '(no passages found)'}\n\n"
                + (f"TOOL RESULTS:\n{tool_results}\n\n" if tool_results else "")
                + f"QUESTION: {question}")
        msgs = [{"role": "system", "content": self.system_message()}]
        for h in (history or [])[-4:]:
            msgs.append(h)
        msgs.append({"role": "user", "content": user})
        g = self.d.get("generation", {})
        raw = self.llm.chat(msgs, stage="agent", temperature=g.get("temperature", 0.1), json_mode=True,
                            max_tokens=g.get("max_tokens", 450))
        out = parse_json(raw)
        if not isinstance(out, dict) or "answer" not in out:
            trace["contract_violations"].append("output was not a JSON object with 'answer'")
            out = {"answer": raw.strip()[:1500], "citations": [], "refused": looks_like_refusal(raw), "confidence": "low"}
        ans = out.get("answer", "")
        if not isinstance(ans, str):
            ans = json.dumps(ans)
            trace["contract_violations"].append("answer was not a string")
        cits = out.get("citations") or []
        if isinstance(cits, str):
            cits = [cits]
        valid_docs = {d.doc_id for d in self.docs}
        clean_cits = []
        for c in cits:
            c = str(c).strip().strip("[]")
            match = next((d for d in valid_docs if d.lower() in c.lower() or c.lower() in d.lower()), None)
            if match:
                clean_cits.append(match)
            else:
                trace["contract_violations"].append(f"citation '{c}' is not a known document")
        refused = out.get("refused")
        if not isinstance(refused, bool):
            refused = str(refused).lower() == "true"
            trace["contract_violations"].append("'refused' was not a boolean")
        trace.update(answer=ans, citations=sorted(set(clean_cits)), refused=refused,
                     confidence=out.get("confidence", "medium"), raw=raw[:2000])
        return trace

    def _run_tools(self, question: str, context: str, trace: dict) -> str:
        specs = "\n".join(f"- {t}: {REGISTRY[t]['description']}" for t in self.d["tools"])
        plan = self.llm.json([{"role": "user", "content": load_prompt(
            "agent_tool_plan", tools=specs, context=context[:3500], question=question)}],
            stage="agent", default={"calls": []}, max_tokens=200)
        results = []
        for call in (plan or {}).get("calls", [])[:2]:
            if not isinstance(call, dict):
                continue
            name = call.get("tool")
            if name not in self.d["tools"]:
                if name:
                    trace["contract_violations"].append(f"planned unavailable tool '{name}'")
                continue
            res = run_tool(name, call.get("args") or {}, self.csv)
            trace["tool_calls"].append({"tool": name, "args": call.get("args"), "result": res[:1500]})
            results.append(f"{name}({json.dumps(call.get('args'))}) -> {res[:1500]}")
        # second round: arithmetic on numbers that only arrived with the first tool results
        used = {c["tool"] for c in trace["tool_calls"]}
        if ("calculator" in self.d["tools"] and "calculator" not in used and results
                and re.search(r"total|cost|how much|discount|surcharge|units|sum|price for \d", question, re.I)):
            plan2 = self.llm.json([{"role": "user", "content": load_prompt(
                "agent_tool_plan", tools=f"- calculator: {REGISTRY['calculator']['description']}",
                context=context[:2000] + "\n\nTOOL RESULTS SO FAR:\n" + "\n".join(results)[:1500], question=question)}],
                stage="agent", default={"calls": []}, max_tokens=150)
            for call in (plan2 or {}).get("calls", [])[:1]:
                if isinstance(call, dict) and call.get("tool") == "calculator":
                    res = run_tool("calculator", call.get("args") or {})
                    trace["tool_calls"].append({"tool": "calculator", "args": call.get("args"), "result": res})
                    results.append(f"calculator({json.dumps(call.get('args'))}) -> {res}")
        return "\n".join(results)
