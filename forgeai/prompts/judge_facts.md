You are a strict grader. Check whether the ANSWER states each expected fact. Meaning matters, not wording;
numbers, units and names must match exactly. Length or politeness earns nothing.

QUESTION: {{question}}

EXPECTED FACTS:
{{facts}}

ANSWER:
"""{{answer}}"""

For each fact return present true/false, and if true, copy the exact words from the ANSWER that state it.

Return JSON: {"facts": [{"id": 1, "present": true, "answer_quote": "..."}]}
