<div align="center">

# 🏭 ForgeAI

### The agent that builds agents

**One-paragraph brief + a folder of documents → a tested RAG agent, its eval set, and an honest quality report.**

[![Tests](https://github.com/nottDJ/forgeai/actions/workflows/tests.yml/badge.svg)](https://github.com/nottDJ/forgeai/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-Qwen2.5--3B%20(open)-orange)
![Backends](https://img.shields.io/badge/backends-Ollama%20%7C%20llama.cpp%20%7C%20Groq-lightgrey)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**[▶ Demo video](https://nottdj.github.io/forgeai/) · [🚀 Live app](https://forgeai-nottdj.streamlit.app)**

[Demo](#demo) · [Overview](#overview) · [Results](#results) · [How it works](#how-it-works) · [Quick start](#quick-start) ·
[Usage](#usage) · [Design decisions](#design-decisions) · [Project layout](#project-layout)

</div>

---

## Demo

<a href="https://nottdj.github.io/forgeai/"><img src="docs/demo/thumbnail.jpg" alt="ForgeAI demo video" width="720"></a>

**[▶ Watch the 7-minute demo video](https://nottdj.github.io/forgeai/)** ([MP4 file](docs/demo/ForgeAI_demo.mp4)): architecture, a live unattended run on an unseen
brief, the groundability guard catching planted gaps, eval generation, the judge, the critic → optimizer loop,
the honest report, the web UI and regression mode.

**[🚀 Live app: forgeai-nottdj.streamlit.app](https://forgeai-nottdj.streamlit.app)**: browse the three demo runs
(reports, agent definitions, generated eval sets) and replay each agent's recorded answers with the judge's verdict.
Building new agents and live chat switch on when a model key is configured (see [Hosting](#hosting)).

## Overview

Admins should be able to describe the assistant they want in one paragraph, point at their documents, and get
back something that works. ForgeAI does that **unattended**:

1. **Interviews** the requester (≤ 5 clarifying questions) and writes a requirements document.
2. **Checks the documents can support the brief** and flags what they can't, so the agent refuses it instead of inventing it.
3. **Generates the agent**: system prompt, retrieval settings, tools and a JSON output contract.
4. **Generates its own test suite** from the documents and **judges** the agent with bias-resistant checks.
5. **Fixes its own failures** in a critic → optimizer loop (≤ 3 targeted fixes, each kept only if it helps).
6. **Reports honestly**: holdout vs dev scores, every remaining failure with its cause, and the judge's own reliability.

Every stage runs on a **small open model** (Qwen2.5-3B-Instruct, 4-bit). The design assumes the model will be
wrong at every stage: inventing test facts, quoting evidence that isn't there, attaching tools nobody asked for,
grading itself generously. So **every model output passes a deterministic check before the pipeline trusts it.**
[`docs/ENGINEERING_LOG.md`](docs/ENGINEERING_LOG.md) documents 17 such failures found during development and the check that now catches each one.

## Results

Three end-to-end runs are committed in [`runs/`](runs), all produced by the same code on a CPU-only 3B model.

| Run | Gaps flagged by the guard | Tools attached | Cases | Dev (optimizer saw) | **Holdout (never seen)** | Loop |
|---|---|---|---|---|---|---|
| [HR policy assistant](runs/hr_policy/REPORT.md) | salary, payroll dates, income tax | — | 20 | 86% → 86% | **83% → 83%** | 2 fixes tried, both reverted, early stop |
| [Ship-spares procurement](runs/ship_spares/REPORT.md) | on-board stock levels | `csv_lookup`, `calculator` | 20 | 87% → 93% | **80% → 80%** | 1 accepted, 2 reverted, early stop |
| [Passage planning (unseen-brief test)](runs/voyage_weather_unattended/REPORT.md) | live weather routed to a tool; one false gap ("check against thresholds") | `weather` | 8 | 100% | 50% (2 cases) | dev all passing |

All flagged gaps were planted on purpose: each brief asks for something its documents do not contain. Every
remaining failure is listed with a diagnosis in its report, and the HR report notes a malformed generated test
rather than hiding it. A [regression run](runs/voyage_weather_unattended/regression/REGRESSION.md) shows a document edit
correctly attributed as *"document changed"* rather than *"agent regression"*.

## How it works

```mermaid
flowchart TD
    A[/"Brief + documents"/] --> B["1 · Intake interviewer<br/>≤5 questions → requirements"]
    B --> C{"2 · Groundability guard<br/>can the docs support each topic?"}
    C -- "most of the brief unsupported" --> X[["Abort with explanation"]]
    C -- "gaps flagged → agent must refuse them" --> H(["Human checkpoint<br/>approve / edit (--interactive)"])
    H --> D["3 · Agent generator<br/>prompt · retrieval · tools · output contract"]
    D --> E["4 · Eval generator<br/>answerable · cross-doc · ambiguous · out-of-scope · tool cases"]
    E --> F["5 · Judge<br/>deterministic checks + verified LLM judge"]
    F --> G{"6 · Critic → optimizer<br/>classify failure → one targeted fix"}
    G -- "dev improved: keep" --> F
    G -- "no gain: revert" --> F
    G -- "pass / budget / 3 iterations" --> R[/"7 · REPORT.md + agent_definition.yaml"/]
```

| # | Stage | Module | What keeps the small model honest |
|---|---|---|---|
| 1 | Intake interviewer | [`intake.py`](forgeai/intake.py) | Hard cap of 5 questions; unanswered questions become logged **ASSUMPTIONS**; a second pass re-lists every ask in the brief so none get dropped |
| 2 | Groundability guard | [`intake.py`](forgeai/intake.py) | Corpus key-term check → concrete question per topic → quoted evidence must be **verbatim and relevant**; live-data topics are routed to tools |
| 3 | Agent generator | [`generator.py`](forgeai/generator.py) | *LLM proposes, rules dispose*: tools need a hard precondition; guardrails re-inserted if the generated prompt omits them; optional 3-way prompt tournament |
| 4 | Eval generator | [`evalgen.py`](forgeai/evalgen.py) | Key facts must occur **verbatim** in the source; leaks, duplicates and "out-of-scope" questions the docs answer are rejected; table/arithmetic cases are **computed**, not generated |
| 5 | Judge | [`judge.py`](forgeai/judge.py) | Per-fact yes/no (no holistic score → no verbosity reward); a "yes" counts only with a quote found in the answer; number grounding; **calibration probes** before scoring |
| 6 | Critic → optimizer | [`optimizer.py`](forgeai/optimizer.py) | Rule-based failure taxonomy; one config change or one appended rule per iteration; accept only if dev improves without breaking a case; **suspect tests are never optimized against** |
| 7 | Reporting | [`report.py`](forgeai/report.py) | Dev/holdout split with overfitting warning, every failure with diagnosis, judge accuracy, caveats, token/latency budget |

Failure categories used by the critic: `retrieval_miss` · `hallucination` · `wrong_refusal` (over / under) · `prompt_defect`.

## Quick start

**Requirements:** Python 3.10+, and one OpenAI-compatible model endpoint.

```bash
git clone https://github.com/nottDJ/forgeai.git
cd forgeai
pip install -r requirements.txt
python -m pytest -q          # deterministic tests, no model needed
```

Pick a model backend (any OpenAI-compatible endpoint works):

| Backend | Setup |
|---|---|
| **Ollama** (local, recommended) | `ollama pull qwen2.5:3b` → `FORGE_BASE_URL=http://localhost:11434/v1` `FORGE_MODEL=qwen2.5:3b` |
| **llama.cpp** (CPU; used for the committed runs) | `python -m llama_cpp.server --model qwen2.5-3b-instruct-q4_k_m.gguf --n_ctx 4096 --port 8080` → `FORGE_BASE_URL=http://localhost:8080/v1` `FORGE_MODEL=qwen2.5-3b-instruct` |
| **Groq** (hosted open model, free tier) | `FORGE_BASE_URL=https://api.groq.com/openai/v1` `FORGE_MODEL=llama-3.1-8b-instant` `FORGE_API_KEY=gsk_...` |

Copy [`.env.example`](.env.example) for reference. On Windows PowerShell set variables with
`$env:FORGE_BASE_URL="http://localhost:11434/v1"`.

## Usage

```bash
# Build an agent from any brief + folder, fully unattended
python forge.py build --brief "I need an assistant that answers ..." --docs path/to/folder --out runs/my_agent

# Interactive: answer the interviewer yourself and approve/edit the requirements before generation
python forge.py build --brief brief.txt --docs folder --out runs/my_agent --interactive

# Reproduce the demos
python forge.py build --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs \
                      --answers demos/hr_policy/requester.yaml --out runs/hr_policy --tournament
python forge.py build --brief demos/ship_spares/brief.txt --docs demos/ship_spares/docs \
                      --answers demos/ship_spares/requester.yaml --out runs/ship_spares

# Chat with any generated agent (CLI or web UI)
python chat.py runs/ship_spares/agent_definition.yaml
streamlit run app.py

# Documents changed? Re-run the old eval set and see what broke, and why
python forge.py regress --run runs/voyage_weather_unattended --docs demos/voyage_weather/docs_v2
```

<details>
<summary><b>All <code>build</code> options</b></summary>

| Flag | Meaning |
|---|---|
| `--interactive` | Ask clarifying questions on the CLI and pause at the requirements checkpoint |
| `--answers FILE` | Scripted requester: YAML with `requester_notes` (answers are drawn only from the notes) or a list of answers |
| `--iterations N` | Max optimizer iterations (capped at 3) |
| `--tournament` | Draft 3 candidate system prompts and let the evals pick the winner |
| `--token-budget N` / `--time-budget-min M` | Hard budget; the loop also stops after two non-improving iterations |
| `--quick` | Small eval set for smoke tests |
| `--force` | Continue even if the guard finds most of the brief unsupported |

</details>

<details>
<summary><b>What a run folder contains</b></summary>

| File | Contents |
|---|---|
| `00_inventory.json` | What the factory saw in the document folder |
| `01_requirements.yaml` | Requirements, clarifying Q&A (requester vs ASSUMED), documented gaps |
| `01_groundability.json` | Per-topic verdicts, questions, verified quotes, discarded claims |
| `02_agent_definition.v0.yaml` | Generated agent before optimization (`02_prompt_candidates.json` with `--tournament`) |
| `03_evalset.json` | Generated cases with sources, key facts, dev/holdout split, and rejected candidates |
| `04_iteration_log.json` | Every fix: what changed, why, cases fixed and broken, score before → after, kept/reverted |
| `05_scorecard.json` · `06_case_results.json` | Metrics per iteration and per-case answers, verdicts and diagnoses |
| `agent_definition.yaml` | **The shipped agent**: load it with `chat.py` or the UI |
| `REPORT.md` | The honest report |

</details>

## Design decisions

- **LLM proposes, rules dispose.** Every model judgement that can hurt the output has a deterministic veto:
  tool preconditions, verbatim-quote checks, number grounding, guardrail post-checks.
- **The optimizer never sees the holdout split.** If fixes overfit the generated tests, the holdout column shows it.
- **One targeted fix per iteration.** A config change or a single appended prompt rule, never a regenerated
  prompt, so every score change has exactly one cause. Fixes that trade one case for another are reverted.
- **Distrust the tests too.** Generated tests can be wrong. Cases where the agent gives a cited, grounded answer to a
  supposedly unanswerable question are flagged *suspect* and reported, not optimized against. An earlier
  version taught the agent to refuse a question its documents answer.
- **The judge is tested before it judges.** Gold, padded, padding-only and number-corrupted answers measure whether
  the judge rewards length or misses wrong numbers.
- **Built for small models.** JSON mode, tolerant parsing, one repair retry and safe defaults on every call; retries
  when the local server restarts; an on-disk response cache makes interrupted runs resumable.

## Project layout

```
forge.py              CLI: build / regress
chat.py               generic chat runner for any agent definition
app.py                Streamlit UI: run the factory, browse reports, chat
forgeai/
  llm.py              OpenAI-compatible client: JSON repair, retries, cache, token budget
  docs.py             PDF/TXT/MD/CSV/DOCX loading, section-aware chunking
  retrieval.py        BM25 + dense (bge-small via fastembed) hybrid with rank fusion
  tools.py            tool registry: csv_lookup, calculator, weather, current_date
  intake.py           interviewer, requirements, human checkpoint, groundability guard
  generator.py        agent definition, tool selection, prompt styles
  runtime.py          agent runtime: retrieve → tools → answer under the output contract
  evalgen.py          eval-set generation and verification
  judge.py            scoring and judge calibration
  optimizer.py        failure taxonomy, fix catalogue, critic → optimizer loop
  report.py           REPORT.md writer
  regression.py       regression mode
  prompts/            every prompt the factory uses, versioned
demos/                briefs, requester notes, documents, and the prompts used to synthesize them
runs/                 committed artifacts of the demo runs
tests/                deterministic unit tests (no model needed)
docs/                 engineering log, hosting guide
```

## Hosting

The live app runs on Streamlit Community Cloud at **https://forgeai-nottdj.streamlit.app**. Without a model key
it opens in *browse mode*; adding `FORGE_API_KEY` (a free Groq key) in the app's secrets enables building agents
and live chat on `llama-3.1-8b-instant`. See [`docs/HOSTING.md`](docs/HOSTING.md) for Hugging Face Spaces and other options.

## License

[MIT](LICENSE) © 2026 Divij K P. Demo documents describe a **fictional** company and were synthesized with the prompts in [`demos/synthesis`](demos/synthesis).
