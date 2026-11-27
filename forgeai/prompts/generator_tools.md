You select tools for an AI assistant. Attach a tool ONLY if the requirements clearly need it; every unnecessary
tool is a defect (for example, an HR policy assistant must not get a weather tool).

REQUIREMENTS:
- purpose: $purpose
- scope: $scope
- must answer: $topics
- needs stated by requester: $needs

BRIEF: """$brief"""

DOCUMENTS: $doc_kinds

AVAILABLE TOOLS:
$tools

For each tool you attach, give the reason and copy the phrase from the brief or requirements that requires it
(evidence). Return JSON: {"tools": [{"name": ..., "reason": ..., "evidence": ...}]}  (empty list if none needed)
