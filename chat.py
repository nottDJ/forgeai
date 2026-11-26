#!/usr/bin/env python3
"""Generic chat runner: loads ANY ForgeAI agent definition and chats with it.

  python chat.py runs/hr_policy/agent_definition.yaml
  python chat.py runs/ship_spares/agent_definition.yaml --show-sources
"""
import argparse
from pathlib import Path

from forgeai.llm import LLM
from forgeai.runtime import Agent, load_definition


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("definition")
    ap.add_argument("--show-sources", action="store_true")
    a = ap.parse_args()
    d = load_definition(a.definition)
    agent = Agent(d, LLM(), base_dir=Path(a.definition).parent)
    print(f"\n{d['name']}  |  tools: {', '.join(d['tools']) or 'none'}  |  docs: {len(agent.docs)}  (type 'exit' to quit)\n")
    history = []
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"exit", "quit"}:
            break
        if not q:
            continue
        t = agent.answer(q, history)
        tag = " [refused]" if t["refused"] else ""
        print(f"\nagent{tag} > {t['answer']}")
        if t.get("citations"):
            print(f"   sources: {', '.join(t['citations'])}")
        for c in t.get("tool_calls", []):
            print(f"   tool: {c['tool']}({c['args']}) -> {c['result'][:200]}")
        if a.show_sources:
            for h in t["retrieved"]:
                print(f"   · {h['chunk_id']}  cov={h['coverage']}")
        print()
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": t["answer"]}]


if __name__ == "__main__":
    main()
