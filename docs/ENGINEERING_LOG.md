# Engineering log: where the small model lied, and what caught it

Every item below was found by **reading the factory's own artifacts** (groundability JSON, eval sets,
per-case results, reports) during development with Qwen2.5-3B, then fixed with a deterministic check and,
where possible, a unit test. This is the "distrust your pipeline" loop applied to the factory itself.

| # | Stage | What the model did | How it showed up | Fix |
|---|---|---|---|---|
| 1 | Groundability guard | Said "Salary information" and "Payroll dates" were **supported**, quoting real but irrelevant sentences | Guard JSON: verbatim quotes about annual leave as "evidence" for payroll | Corpus key-term check before any LLM call; quotes must be verbatim **and** relevant (shared key term or embedding similarity ≥ 0.6) |
| 2 | Groundability guard | The fix over-corrected: real topics ("per diem amounts") flagged unsupported, run aborted | Abort with 3 false gaps; questions like "what is MY leave balance" | Topic → concrete user question + open "what do the documents say" question; partial = docs state rules but not the concrete record |
| 3 | Groundability guard | "Salary" mentioned once in passing ("recovered from salary") counted as coverage | Salary judged partial | Topic whose key terms occur in ≤ 1 passage and isn't fully answered → unsupported |
| 4 | Groundability guard | "Travel claims" judged unanswerable although a whole policy covers it | HR run flagged it as a gap | LLM "unsupported" overridden to partial (flagged for review) when key terms occur in ≥ 5 passages with strong retrieval |
| 5 | Requirements | A 3B model filling a large JSON form **dropped topics** the brief asked for (on-board stock, supplier comparison) | Guard never saw the planted gap | Second, focused "list every ask in the brief" pass merged into must-answer topics |
| 6 | Tool selection | Did not propose the calculator although the brief says "work out order totals including discounts" | Ship agent had only csv_lookup | The requester's own words in the brief count as a strong signal (with a precondition check) |
| 7 | Tool selection | The scripted requester said calculations are "not expected"; the regex matched "calculat" and attached a calculator to the HR agent | HR tool table | Strong signals only from the brief, with a negation window; unit test |
| 8 | Eval generator | Key facts that weren't the answer ("Version 2.3" for an effective-date question); whole sentences as facts | Eval set review | Self-consistency: keep facts the generator's own answer contains; facts ≤ 12 words; no title/header facts in cross-doc cases; no file names in questions |
| 9 | Eval generator | "Out-of-scope" questions that the documents answer (hybrid-work eligibility) | Optimizer appended a rule telling the agent to **refuse** hybrid questions, making the product worse to satisfy a bad test | Near-miss tests verified against the docs; under-refusals with cited, grounded answers flagged **suspect test**; suspect tests are reported, **never optimized against** |
| 10 | Eval generator | CSV facts kept the column label ("unit_price_usd: 186.40") | Correct answers "$186.40" failed in the ship report | Strip `label:` from table facts; unit test |
| 11 | Judge (grounding) | Flagged sentences that are in the context, and a literal "..." placeholder, as hallucinations | Two false hallucinations in the first smoke run | A judge "unsupported" claim only counts if it is in the answer and its numbers/terms are absent from the sources; unit test |
| 12 | Judge (numbers) | Correct arithmetic (6 × $96.00 = $576) counted as an invented number | Ship case_20 | Numbers one arithmetic step from question/context numbers (products, sums, % discounts/surcharges) are grounded; unit test |
| 13 | Runtime | Small model cites non-existent documents and returns `"refused": "no"` | Contract test | Citations filtered to real doc ids, violations logged per case; unit test |
| 14 | Groundability guard (unseen brief) | Called "current wind conditions" a document gap and **aborted the run**: live data is the weather tool's job | Third, unseen brief (`demos/voyage_weather`) | Live-data topics are classified `tool` (served by a live tool) and excluded from the gap ratio |
| 15 | Groundability guard (unseen brief) | The "kept despite LLM" rule needed ≥ 5 passages; a one-file folder has ~3 chunks, so the document's own title topic was a "gap" | Same run | Threshold made relative (≥ 30% of passages, min 2); markdown `#` headings now recognised by the chunker |
| 16 | Eval generator (open) | Generated a malformed question ("maximum amount for which a claim must be submitted") whose expected facts answer a different question (the 30-day deadline) | HR report case_07 | **Not fixed**: no deterministic check catches a question/answer mismatch. Candidate fix: ask a second model to answer the generated question from the source passage and keep the case only if it reproduces the key facts |
| 17 | Groundability guard → eval set | The question generator returned a template placeholder (`{topic_1_question}`), which became a refusal test | Spotted while reviewing the HR eval set for the demo video | Generated questions with braces or under 4 words are discarded (topic falls back to the open question); refusal tests never use them |

## Infrastructure lessons
* Running on a 2-core CPU, the model server was OOM-killed twice (once by a RAM prompt cache, once by a second
  embedding process). The LLM client now retries with back-off and a watchdog restarts the server; an
  interrupted run resumes from the on-disk response cache.
* Answering all eval cases before judging them keeps consecutive agent calls on the same system-prompt prefix,
  so the server reuses its KV cache (~600 instead of ~1,100 prompt tokens evaluated per call).
