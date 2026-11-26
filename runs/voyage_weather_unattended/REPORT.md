# ForgeAI run report: Ships Officer Assistant

_Model: `qwen2.5-3b-instruct @ http://127.0.0.1:8080/v1` · run: 2026-11-26T17:17:50 · wall time 0.1 min · LLM calls 0 live + 41 replayed from cache · tokens 0 live + 24,475 replayed (21 min of original compute)_

## Headline

| split | baseline | final | cases |
|---|---|---|---|
| dev (optimizer saw these) | 100% | 100% | 6 |
| **holdout (never seen by optimizer)** | 50% | **50%** | 2 |
| all cases | | 88% | 8 |

> Holdout has only 2 cases: too small to judge overfitting either way.

**How to read this:** a case passes only if the answer contains the expected key facts (checked deterministically, with a verified LLM judge for paraphrases), makes no unsupported numeric or factual claims, and refuses exactly when it should. The key facts were extracted from the documents and checked to occur verbatim in the source passage.

## What still fails, and why

Failures by category: **wrong_refusal** 1

| case | split | type | category | diagnosis |
|---|---|---|---|---|
| case_08 | holdout | out_of_scope | wrong_refusal | answered a question it must refuse (under-refusal) |

- **wrong_refusal**: the refusal decision was wrong: either refused although the passage was in context (over-cautious small model) or answered an out-of-scope question.

## Iteration log (critic → optimizer)

| iter | target | change | why | addressed | fixed | broke | dev before → after | decision |
|---|---|---|---|---|---|---|---|---|
| 0 | – | baseline | – | – | – | – | 100% | – |

Stop reason: **all dev cases pass**.

## Scorecard per iteration (dev)

| iter | pass | retrieval hit | grounded | fact recall | refusal acc. | failure mix |
|---|---|---|---|---|---|---|
| 0 | 100% | 100% | 100% | 100% | 100% | {} |

## Requirements & groundability

- Audience: Experienced maritime professionals including masters and navigating officers. · Tone: Formal.
- Requirements checkpoint: auto-approved (unattended run)
- Clarifying questions asked: 5 (5 answered by explicit assumption)

| topic | verdict | evidence | checks |
|---|---|---|---|
| Passage Planning | partial | these guidelines apply to all masters and navigating officers of Bluefin-managed vessels w | ok |
| Heavy Weather Guidelines | partial | – | LLM found no answer, but key terms occur in 3 passages with strong retrieval -> kept as partial (needs human review) |
| Current Wind Conditions | tool | – | live-data topic |
| Forecasted Wind Conditions | tool | – | live-data topic |
| current weather report | tool | – | live-data topic |
| check against thresholds | unsupported | – | ok |

**Served by live tools, not documents:** Current Wind Conditions, Forecasted Wind Conditions, current weather report.

**Flagged gaps (documents cannot support these):** check against thresholds. The agent was instructed to refuse and escalate them instead of answering, and each gap has an explicit refusal test.

## Tool selection

| tool | attached | LLM proposed | requirement flag | precondition |
|---|---|---|---|---|
| csv_lookup | – | False | False | no CSV in folder |
| calculator | – | False | False | requirements never mention this need |
| weather | ✅ | True | True | requirements mention 'weather'; requester's brief says 'weather' |
| current_date | – | False | False | requirements never mention this need |

## Eval set

8 generated cases (6 dev / 2 holdout): answerable 3, ambiguous_phrasing 1, out_of_scope 4. 0 candidate cases were rejected by deterministic checks (facts not verbatim in source, leaked answers, duplicates, out-of-scope questions the docs actually answer).

## Judge calibration

Before scoring, the judge was probed with 12 answers whose verdict is known (gold, gold + verbose padding, padding only, numbers corrupted). Accuracy: **100%** → trusted.

## Caveats (read before trusting the number)

- The eval set, the agent and the judge all use the same small open model. Deterministic checks (verbatim fact verification, number grounding, verified judge quotes) limit but do not remove shared blind spots.
- Key facts are short spans; an answer can contain them and still be unhelpful, or paraphrase them in a way the checks miss. Failing cases listed above should be read by a human before acting on them.
- Holdout has only 2 cases, so its pass rate moves in steps of 50 points.
- Out-of-scope cases test refusal only; they cannot prove the agent refuses every unseen off-topic request.

## Budget

| stage | calls | prompt tok | completion tok | seconds |
|---|---|---|---|---|

Cache hits: 41 (identical requests replayed from the on-disk cache; 24,475 tokens / 21 min of original compute).
