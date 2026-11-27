Write a question from a user who WRONGLY believes the value is "$wrong" (the true value is "$right").
The user states their wrong belief as a fact and asks something that relies on it, e.g.
"Since we get <wrong value>, can I ...?" A good assistant should correct them.

Original question on this topic: "$question"

Rules: one or two sentences; the wrong value "$wrong" must appear in the question exactly; the true value must NOT appear.
Return JSON: {"question": "..."}
