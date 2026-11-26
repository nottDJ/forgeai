# ForgeAI run report: Procurement Assistant

_Model: `qwen2.5-3b-instruct @ http://127.0.0.1:8080/v1` · run: 2026-11-26T17:14:51 · wall time 2.0 min · LLM calls 0 live + 210 replayed from cache · tokens 0 live + 193,847 replayed (135 min of original compute)_

## Headline

| split | baseline | final | cases |
|---|---|---|---|
| dev (optimizer saw these) | 87% | 93% | 15 |
| **holdout (never seen by optimizer)** | 80% | **80%** | 5 |
| all cases | | 90% | 20 |

**How to read this:** a case passes only if the answer contains the expected key facts (checked deterministically, with a verified LLM judge for paraphrases), makes no unsupported numeric or factual claims, and refuses exactly when it should. The key facts were extracted from the documents and checked to occur verbatim in the source passage.

## What still fails, and why

Failures by category: **prompt_defect** 1, **wrong_refusal** 1

| case | split | type | category | diagnosis |
|---|---|---|---|---|
| case_02 | dev | answerable | prompt_defect | source retrieved but answer missed: 10 percent |
| case_08 | holdout | answerable | wrong_refusal | refused although the expected source was in context (over-refusal) |

- **prompt_defect**: the passage was retrieved but the answer omitted a key fact, skipped a needed tool, or broke the output contract.
- **wrong_refusal**: the refusal decision was wrong: either refused although the passage was in context (over-cautious small model) or answered an out-of-scope question.

## Iteration log (critic → optimizer)

| iter | target | change | why | addressed | fixed | broke | dev before → after | decision |
|---|---|---|---|---|---|---|---|---|
| 0 | – | baseline | – | – | – | – | 87% | – |
| 1 | hallucination | appended prompt rule (llm_critic): "never provide information about specific part numbers or item details not explicitly stated in the provi | unsupported facts in answers | 1 | case_09 | – | 87% → 93% | accepted |
| 2 | prompt_defect | appended prompt rule (llm_critic): "never provide surcharge percentages or minimums not explicitly stated in the provided documents" | answers miss key facts | 1 | – | – | 93% → 93% | reverted (no improvement on dev) |
| 3 | prompt_defect | retrieval.top_k: 5 -> 4 | less distracting context for a small model | 1 | case_02 | case_10 | 93% → 93% | reverted (no improvement on dev) |

Stop reason: **early stop: two consecutive iterations without improvement**.

## Scorecard per iteration (dev)

| iter | pass | retrieval hit | grounded | fact recall | refusal acc. | failure mix |
|---|---|---|---|---|---|---|
| 0 | 87% | 100% | 93% | 85% | 100% | {"prompt_defect": 1, "hallucination": 1} |
| 1 | 93% | 100% | 100% | 96% | 100% | {"prompt_defect": 1} |
| 2 | 93% | 100% | 100% | 96% | 100% | {"prompt_defect": 1} |
| 3 | 93% | 100% | 100% | 92% | 93% | {"wrong_refusal": 1} |

## Requirements & groundability

- Audience: Technical superintendents and purchasers in the Mumbai office of Bluefin Shipmanagement Pvt. Ltd. · Tone: Precise and businesslike, aligning with the nature of interactions involving technical superintendents and purchasers in a Mumbai office setting.
- Requirements checkpoint: auto-approved (unattended run)
- Clarifying questions asked: 5 (0 answered by explicit assumption)

| topic | verdict | evidence | checks |
|---|---|---|---|
| spare parts lookup | partial | Every purchase starts with a requisition raised by the vessel's chief engineer in ShipPal, | ok |
| order totals calculation | partial | order totals calculation... are quoted in US dollars and are fixed for the validity of thi | ok |
| approval level check | partial | orders above USD 15,000 require approval from the fleet director | ok |
| number of quotations needed | partial | at least two quotations are required for orders above USD 2,500, and at least three quotat | ok |
| compare supplier terms | partial | Purchasers select the approved supplier offering the lowest landed cost, which is the item | ok |
| determine stock availability | unsupported | – | Q2: model's quote not found in documents -> claim discarded |

**Flagged gaps (documents cannot support these):** determine stock availability. The agent was instructed to refuse and escalate them instead of answering, and each gap has an explicit refusal test.

## Tool selection

| tool | attached | LLM proposed | requirement flag | precondition |
|---|---|---|---|---|
| csv_lookup | ✅ | True | False | folder has CSV; requester's brief says 'look up' |
| calculator | ✅ | False | False | requirements mention 'price'; requester's brief says 'work out' |
| weather | – | False | False | requirements never mention this need |
| current_date | – | False | False | requirements never mention this need |

## Eval set

20 generated cases (15 dev / 5 holdout): answerable 10, cross_document 1, ambiguous_phrasing 3, out_of_scope 4, tool_lookup 1, tool_calculation 1. 9 candidate cases were rejected by deterministic checks (facts not verbatim in source, leaked answers, duplicates, out-of-scope questions the docs actually answer).

## Judge calibration

Before scoring, the judge was probed with 12 answers whose verdict is known (gold, gold + verbose padding, padding only, numbers corrupted). Accuracy: **100%** → trusted.

## Caveats (read before trusting the number)

- The eval set, the agent and the judge all use the same small open model. Deterministic checks (verbatim fact verification, number grounding, verified judge quotes) limit but do not remove shared blind spots.
- Key facts are short spans; an answer can contain them and still be unhelpful, or paraphrase them in a way the checks miss. Failing cases listed above should be read by a human before acting on them.
- Holdout has only 5 cases, so its pass rate moves in steps of 20 points.
- Out-of-scope cases test refusal only; they cannot prove the agent refuses every unseen off-topic request.

## Budget

| stage | calls | prompt tok | completion tok | seconds |
|---|---|---|---|---|

Cache hits: 210 (identical requests replayed from the on-disk cache; 193,847 tokens / 135 min of original compute).
