#!/usr/bin/env python3
"""ForgeAI command line.

  python forge.py build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr_policy
  python forge.py build --brief brief.txt --docs folder --out runs/x --interactive      # live interview + checkpoint
  python forge.py build ... --answers demos/hr_policy/requester.yaml                    # scripted requester notes
  python forge.py regress --run runs/hr_policy --docs new_docs_folder                   # docs changed: what broke?
"""
import argparse
import json
import sys
from pathlib import Path

import yaml


def main():
    ap = argparse.ArgumentParser(prog="forge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build, test and improve an agent from a brief + documents")
    b.add_argument("--brief", required=True, help="path to a text file, or the brief itself in quotes")
    b.add_argument("--docs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--interactive", action="store_true", help="ask clarifying questions on the CLI and pause for approval")
    b.add_argument("--answers", help="YAML list of answers to the clarifying questions (scripted requester)")
    b.add_argument("--iterations", type=int, default=3)
    b.add_argument("--tournament", action="store_true", help="draft 3 candidate prompts and let the evals pick")
    b.add_argument("--token-budget", type=int, default=None)
    b.add_argument("--time-budget-min", type=float, default=None, help="stop optimizing after this many minutes")
    b.add_argument("--quick", action="store_true", help="tiny eval set, for smoke-testing the pipeline")
    b.add_argument("--force", action="store_true", help="continue even if most topics are unsupported by the docs")

    r = sub.add_parser("regress", help="re-run an old eval set against an agent regenerated on changed documents")
    r.add_argument("--run", required=True)
    r.add_argument("--docs", required=True)
    args = ap.parse_args()

    from forgeai.pipeline import run_factory
    if args.cmd == "build":
        brief = Path(args.brief).read_text() if Path(args.brief).exists() else args.brief
        answers = yaml.safe_load(Path(args.answers).read_text()) if args.answers else None
        run_factory(brief, args.docs, args.out, mode="interactive" if args.interactive else "unattended",
                    answers=answers, max_iters=min(3, args.iterations), tournament=args.tournament,
                    token_budget=args.token_budget, time_budget_min=args.time_budget_min, force=args.force,
                    quick=args.quick)
    elif args.cmd == "regress":
        from forgeai.regression import regress
        regress(args.run, args.docs)


if __name__ == "__main__":
    sys.exit(main())
