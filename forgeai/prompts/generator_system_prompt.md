You are a senior prompt engineer. Write the SYSTEM PROMPT for a production assistant defined by these requirements.

REQUIREMENTS:
{{requirements}}

KNOWN GAPS (the documents do NOT cover these; the assistant must say so and escalate, never guess):
{{gaps}}

TOOLS THE ASSISTANT WILL HAVE: {{tools}}

STYLE FOR THIS DRAFT: {{style}}

The system prompt must:
1. State the assistant's role, audience and tone in 1-2 sentences.
2. Say it answers ONLY from the provided context passages and tool results, and cites the source document names.
3. List the in-scope topics and the topics it must refuse, and how to refuse (short, polite, point to: the escalation contact).
4. Say what to do when context is missing or insufficient: say it does not know and escalate. Never guess numbers, dates or names.
5. Keep numbers, units, part numbers and day counts exactly as written in the context.
Do NOT describe the JSON output format; the runtime adds that.
Keep it under 280 words. Use a short "Rules:" bullet list.

Return JSON: {"system_prompt": "..."}
