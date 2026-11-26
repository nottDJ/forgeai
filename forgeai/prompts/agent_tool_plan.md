Decide if a tool call is needed before answering the user's question.

AVAILABLE TOOLS:
{{tools}}

CONTEXT ALREADY RETRIEVED (may already contain the answer):
{{context}}

QUESTION: {{question}}

If the context already answers it and no arithmetic or live data is needed, use no tool.
Use "calculator" whenever the answer needs arithmetic (multiply, add, discount): write the full expression with the numbers.
Use "csv_lookup" to fetch table rows for specific items, part numbers or codes.
You may plan up to 2 calls; a calculator call may use numbers from the context.

Return JSON: {"calls": [{"tool": "name", "args": {}}]}  (empty list if no tool is needed)
