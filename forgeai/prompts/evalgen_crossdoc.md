You write a test question that can only be answered by combining TWO passages from different documents.
Users: {{audience}}

PASSAGE A (from {{doc_a}}):
"""{{passage_a}}"""

PASSAGE B (from {{doc_b}}):
"""{{passage_b}}"""

Write ONE natural question whose full answer needs one fact from A AND one fact from B.
key_facts_a: 1-2 short phrases copied VERBATIM from passage A. key_facts_b: 1-2 short phrases copied VERBATIM from passage B.
If the passages share no sensible connection, still write the best two-part question a user might ask in one message.

Return JSON: {"question": "...", "answer": "...", "key_facts_a": ["..."], "key_facts_b": ["..."]}
