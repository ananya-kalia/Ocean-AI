You check whether a document collection can support a topic an assistant is required to answer.

TOPIC: "$topic"

The most relevant passages retrieved from the documents:
$passages

Decide:
- "supported": the passages contain concrete information an assistant could use to answer typical questions on this topic.
- "partial": the passages touch the topic but leave important parts unanswered (say which in note).
- "unsupported": the passages do not contain information about this topic (a passing mention of a keyword does not count).

If supported or partial, copy ONE sentence verbatim from the passages as evidence_quote and list the doc ids it came from.
Return JSON: {"topic": ..., "status": ..., "evidence_docs": [...], "evidence_quote": ..., "note": ...}
