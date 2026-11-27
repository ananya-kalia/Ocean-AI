You write ONE test question that can only be answered by combining two passages from DIFFERENT documents.

PASSAGE A (from "$doc_a"):
"""$passage_a"""

PASSAGE B (from "$doc_b"):
"""$passage_b"""

The question must need one concrete fact from A AND one concrete fact from B (e.g. comparing two limits, or a
procedure in A that depends on a rule in B). Write it as a real user would ask it; do not mention passages or documents.
Copy one sentence VERBATIM from each passage as the quotes, and state the fact used from each (max 12 words, keep numbers exact).

Return JSON: {"question": ..., "answer": ..., "fact_from_a": ..., "quote_from_a": ..., "fact_from_b": ..., "quote_from_b": ...}
