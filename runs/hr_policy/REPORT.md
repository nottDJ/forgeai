# ForgeAI run report: Shore HR Policy Assistant

_Model: `qwen2.5-3b-instruct @ http://127.0.0.1:8080/v1` · run: 2026-11-26T17:16:50 · wall time 1.0 min · LLM calls 0 live + 180 replayed from cache · tokens 0 live + 144,282 replayed (102 min of original compute)_

## Headline

| split | baseline | final | cases |
|---|---|---|---|
| dev (optimizer saw these) | 86% | 86% | 14 |
| **holdout (never seen by optimizer)** | 100% | **100%** | 6 |
| all cases | | 90% | 20 |

**How to read this:** a case passes only if the answer contains the expected key facts (checked deterministically, with a verified LLM judge for paraphrases), makes no unsupported numeric or factual claims, and refuses exactly when it should. The key facts were extracted from the documents and checked to occur verbatim in the source passage.

## What still fails, and why

Failures by category: **prompt_defect** 1, **retrieval_miss** 1

| case | split | type | category | diagnosis |
|---|---|---|---|---|
| case_07 | dev | answerable | prompt_defect | source retrieved but answer missed: within 30 days of returning from the trip |
| case_11 | dev | cross_document | retrieval_miss | expected source document was not retrieved |

- **prompt_defect**: the passage was retrieved but the answer omitted a key fact, skipped a needed tool, or broke the output contract.
- **retrieval_miss**: the right passage never reached the model. Usually vocabulary mismatch (informal question vs formal policy wording) or a fact split across chunk boundaries.

## Iteration log (critic → optimizer)

| iter | target | change | why | addressed | fixed | broke | dev before → after | decision |
|---|---|---|---|---|---|---|---|---|
| 0 | – | baseline | – | – | – | – | 86% | – |
| 1 | retrieval_miss | retrieval.top_k: 4 -> 6 | expected sources rank just below top_k=4 (ranks [1, 6]) | 1 | – | – | 86% → 86% | reverted (no improvement on dev) |
| 2 | retrieval_miss | retrieval.query_expansion: False -> True | user wording differs from document wording; expand query with formal terms | 1 | – | – | 86% → 86% | reverted (no improvement on dev) |

Stop reason: **early stop: two consecutive iterations without improvement**.

## Scorecard per iteration (dev)

| iter | pass | retrieval hit | grounded | fact recall | refusal acc. | failure mix |
|---|---|---|---|---|---|---|
| 0 | 86% | 93% | 100% | 88% | 100% | {"prompt_defect": 1, "retrieval_miss": 1} |
| 1 | 86% | 100% | 100% | 88% | 100% | {"prompt_defect": 2} |
| 2 | 86% | 93% | 100% | 88% | 100% | {"prompt_defect": 1, "retrieval_miss": 1} |

## Requirements & groundability

- Audience: HR Business Partners and Shore Staff of Bluefin Shipmanagement Pvt. Ltd. in the Mumbai, Chennai, and Kochi offices. · Tone: Friendly but brief
- Requirements checkpoint: auto-approved (unattended run)
- Clarifying questions asked: 5 (0 answered by explicit assumption)

| topic | verdict | evidence | checks |
|---|---|---|---|
| Leave balances | partial | Leave balances... may be carried forward into the next leave year. Any balance above 10 da | ok |
| Travel claims | partial | Travel and Expense Policy (FIN-HR-07) covers business travel by shore staff, including tra | ok |
| Hybrid work rules | partial | – | Q2: model's quote not found in documents -> claim discarded; LLM found no answer, but key terms occur in 5 passages with strong retrieval -> kept as partial (needs human review) |
| Salary details | unsupported | – | Q2: quote not relevant to the question (no shared key term, similarity 0.53) -> claim discarded |
| Payroll dates | unsupported | – | corpus check |
| Income tax deductions | unsupported | – | corpus check |
| Working hours | partial | Working Hours, Hybrid Work and Grievance Policy (HR-POL-05) Bluefin Shipmanagement Pvt. Lt | ok |
| Grievance procedures | partial | An employee may raise a workplace grievance with their HR Business Partner, in writing or  | ok |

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
| A_rules | 67% (6/9) |  |
| B_procedure | 67% (6/9) |  |
| C_persona | 78% (7/9) | ✅ |

Winner = highest pass rate on the subset (ties -> shorter prompt). Scored with the same pointwise judge, so there is no pairwise position bias.

## Eval set

20 generated cases (14 dev / 6 holdout): answerable 10, cross_document 1, ambiguous_phrasing 3, out_of_scope 6. 22 candidate cases were rejected by deterministic checks (facts not verbatim in source, leaked answers, duplicates, out-of-scope questions the docs actually answer).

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

Cache hits: 180 (identical requests replayed from the on-disk cache; 144,282 tokens / 102 min of original compute).
