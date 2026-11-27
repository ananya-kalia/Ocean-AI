You write test questions for an assistant whose users are: $audience.
Below is ONE passage from the document "$doc_id".

PASSAGE:
"""$passage"""

Write $n question(s) that a real user might ask and that THIS passage fully answers.
Rules:
- The question must be answerable from the passage alone, about a concrete detail (a number, limit, condition,
  procedure, name, deadline, price ...).
- Do not mention "the passage" or "the document" in the question. Write as a user would speak.
- Do not copy the answer into the question.
- key_facts: 1-3 short atomic facts (max 12 words each) that a correct answer MUST contain, worded as in the passage,
  keeping numbers exactly.
- evidence_quote: one sentence copied VERBATIM from the passage that contains the answer.

Return JSON: {"items": [{"question": ..., "answer": ..., "key_facts": [...], "evidence_quote": ...}]}
