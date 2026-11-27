# ForgeAI run report: Shore HR Policy Assistant

_Model: `qwen2.5-3b-instruct @ http://127.0.0.1:8080/v1` · run: 2026-11-27T20:08:35 · wall time 24.0 min · LLM calls 37 live + 163 replayed from cache · tokens 36,299 live + 109,477 replayed (98 min of original compute)_

## Headline

| split | baseline | final | cases |
|---|---|---|---|
| dev (optimizer saw these) | 86% | 86% | 14 |
| **holdout (never seen by optimizer)** | 83% | **83%** | 6 |
| all cases | | 85% | 20 |

**How to read this:** a case passes only if the answer contains the expected key facts (checked deterministically, with a verified LLM judge for paraphrases), makes no unsupported numeric or factual claims, and refuses exactly when it should. The key facts were extracted from the documents and checked to occur verbatim in the source passage.

## What still fails, and why

Failures by category: **prompt_defect** 1, **retrieval_miss** 1, **wrong_refusal** 1

| case | split | type | category | diagnosis |
|---|---|---|---|---|
| case_07 | dev | answerable | prompt_defect | source retrieved but answer missed: within 30 days of returning from the trip |
| case_11 | dev | cross_document | retrieval_miss | expected source document was not retrieved |
| case_09 | holdout | answerable | wrong_refusal | refused although the expected source was in context (over-refusal) |

- **prompt_defect**: the passage was retrieved but the answer omitted a key fact, skipped a needed tool, or broke the output contract.
- **retrieval_miss**: the right passage never reached the model. Usually vocabulary mismatch (informal question vs formal policy wording) or a fact split across chunk boundaries.
- **wrong_refusal**: the refusal decision was wrong: either refused although the passage was in context (over-cautious small model) or answered an out-of-scope question.

## Iteration log (critic → optimizer)

| iter | target | change | why | addressed | fixed | broke | dev before → after | decision |
|---|---|---|---|---|---|---|---|---|
| 0 | – | baseline | – | – | – | – | 86% | – |
| 1 | retrieval_miss | retrieval.top_k: 4 -> 6 | expected sources rank just below top_k=4 (ranks [1, 6]) | 1 | – | case_20 | 86% → 79% | reverted (no improvement on dev) |
| 2 | retrieval_miss | retrieval.query_expansion: False -> True | user wording differs from document wording; expand query with formal terms | 1 | – | case_20 | 86% → 79% | reverted (no improvement on dev) |

Stop reason: **early stop: two consecutive iterations without improvement**.

## Scorecard per iteration (dev)

| iter | pass | retrieval hit | grounded | fact recall | refusal acc. | failure mix |
|---|---|---|---|---|---|---|
| 0 | 86% | 93% | 100% | 89% | 100% | {"prompt_defect": 1, "retrieval_miss": 1} |
| 1 | 79% | 100% | 100% | 85% | 100% | {"prompt_defect": 3} |
| 2 | 79% | 93% | 100% | 85% | 100% | {"prompt_defect": 2, "retrieval_miss": 1} |

## Requirements & groundability

- Audience: HR Business Partners and Shore Staff of Bluefin Shipmanagement Pvt. Ltd. in the Mumbai, Chennai, and Kochi offices. · Tone: Friendly but brief
- Requirements checkpoint: auto-approved (unattended run)
- Clarifying questions asked: 5 (0 answered by explicit assumption)

| topic | verdict | evidence | checks |
|---|---|---|---|
| Leave balances | supported | Unused annual leave of up to 10 days may be carried forward into the next leave year. Any  | ok |
| Travel claims | supported | Expense claims must be submitted in PeopleDeck within 30 days of returning from the trip | ok |
| Hybrid work rules | supported | Hybrid-eligible employees receive an internet reimbursement of INR 1,000 per month, claime | ok |
| Salary details | unsupported | – | ok |
| Payroll dates | unsupported | – | corpus check |
| Income tax deductions | unsupported | – | corpus check |
| Working hours | supported | the standard working day for shore staff is 9 hours including a 1-hour lunch break, Monday | ok |
| Grievance procedures | supported | An employee may raise a workplace grievance with their HR Business Partner, in writing or  | ok |

**Flagged gaps (documents cannot support these):** Salary details, Payroll dates, Income tax deductions. The agent was instructed to refuse and escalate them instead of answering, and each gap has an explicit refusal test.

## Tool selection

| tool | attached | LLM proposed | requirement flag | precondition |
|---|---|---|---|---|
| csv_lookup | – | False | False | no CSV in folder |
| calculator | – | False | False | requirements mention 'calculat' |
| weather | – | False | False | requirements never mention this need |
| current_date | – | False | False | requirements never mention this need |

## Prompt tournament

| candidate | pass on tournament subset | chosen |
|---|---|---|
| A_rules | 78% (7/9) | ✅ |
| B_procedure | 78% (7/9) |  |
| C_persona | 78% (7/9) |  |

Winner = highest pass rate on the subset (ties -> shorter prompt). Scored with the same pointwise judge, so there is no pairwise position bias.

## Eval set

20 generated cases (14 dev / 6 holdout): answerable 11, cross_document 1, ambiguous_phrasing 3, out_of_scope 5. 27 candidate cases were rejected by deterministic checks (facts not verbatim in source, leaked answers, duplicates, out-of-scope questions the docs actually answer).

## Judge calibration

Before scoring, the judge was probed with 12 answers whose verdict is known (gold, gold + verbose padding, padding only, numbers corrupted). Accuracy: **100%** → trusted.

## Caveats (read before trusting the number)

- The eval set, the agent and the judge all use the same small open model. Deterministic checks (verbatim fact verification, number grounding, verified judge quotes) limit but do not remove shared blind spots.
- Key facts are short spans; an answer can contain them and still be unhelpful, or paraphrase them in a way the checks miss. Failing cases listed above should be read by a human before acting on them.
- Holdout has only 6 cases, so its pass rate moves in steps of 17 points.
- Out-of-scope cases test refusal only; they cannot prove the agent refuses every unseen off-topic request.

## Budget

| stage | calls | prompt tok | completion tok | seconds |
|---|---|---|---|---|
| agent | 32 | 30,473 | 1,836 | 1206 |
| judge | 5 | 3,838 | 152 | 171 |

Cache hits: 163 (identical requests replayed from the on-disk cache; 109,477 tokens / 98 min of original compute).
