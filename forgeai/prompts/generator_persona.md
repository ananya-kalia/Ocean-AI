Write the opening paragraph of a system prompt for an AI assistant. Style: $style_desc

Requirements:
- name: $agent_name
- purpose: $purpose
- audience: $audience
- tone: $tone
- scope: $scope

Write 3-5 sentences in second person ("You are ..."). Say who the assistant serves, what it helps with, how it
should sound, and that it answers only from the company documents supplied with each question.
Do NOT list rules about output format, citations or refusals - those are added separately.
Do NOT invent policies, numbers or facts.

Return JSON: {"persona": "..."}
