You write test questions for an assistant whose users are: $audience.
Below is ONE passage from the document "$doc_id".

PASSAGE:
"""$passage"""

Write $n question(s) that a real user might ask and that THIS passage answers.
Rules:
- Ask about a substantive rule or detail: an amount, limit, number of days, deadline, condition, approver, procedure,
  price, quantity. Never ask about document metadata (version numbers, effective dates of the document, owners).
- Write as a user would speak, in one sentence. Do not mention "the passage", "the document" or "the policy text".
- Do not put the answer in the question.
- answer: a one-sentence correct answer.
- key_facts: the exact answer span(s) copied from the passage, as SHORT as possible (2-8 words, e.g. "USD 70 per day",
  "within 30 days", "department head approval"). Usually exactly one; two only if the question asks two things.
  Do not include section numbers like "2.1".
- evidence_quote: the one sentence from the passage, copied VERBATIM, that contains the answer.

Return JSON: {"items": [{"question": ..., "answer": ..., "key_facts": [...], "evidence_quote": ...}]}
