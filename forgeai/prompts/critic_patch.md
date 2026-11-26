You are fixing ONE defect in an assistant's system prompt. Do not rewrite the prompt.

CURRENT SYSTEM PROMPT:
"""{{prompt}}"""

FAILURE CATEGORY: {{category}}
FAILING EXAMPLES:
{{examples}}

Write ONE new rule (max 45 words) to append to the prompt's rules that would prevent these failures without breaking correct behaviour.
Be specific to the pattern in the examples. Do not mention the examples' exact questions.

Return JSON: {"rule": "...", "rationale": "one sentence"}
