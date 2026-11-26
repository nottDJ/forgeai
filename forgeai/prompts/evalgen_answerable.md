You write test questions for a document question-answering assistant used by: {{audience}}.

SOURCE PASSAGE (from {{doc_id}}):
"""{{passage}}"""

Write ONE realistic question a user would ask that this passage answers precisely.
- The question must make sense on its own (do not say "according to the passage").
- The answer must be fully supported by the passage.
- key_facts: 1 to 3 SHORT phrases (2-8 words each) copied VERBATIM from the passage that a correct answer must contain. Prefer numbers, durations, amounts, names, codes.
{{avoid}}
Return JSON: {"question": "...", "answer": "...", "key_facts": ["..."]}
