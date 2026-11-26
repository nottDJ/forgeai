Choose which tools an assistant needs. Attaching a tool the requirements do not need is a defect (for example, an HR policy assistant with a weather tool).

REQUIREMENTS:
{{requirements}}

DOCUMENT KINDS IN FOLDER: {{kinds}}

AVAILABLE TOOLS:
{{registry}}

For every tool decide attach true/false. If true, the justification must quote a phrase from the REQUIREMENTS that shows the need.

Return JSON: {"tools": [{"name": "...", "attach": true, "justification_quote": "..."}]}
