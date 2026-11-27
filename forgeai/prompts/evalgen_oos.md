You write test questions that an assistant MUST REFUSE.

The assistant: $purpose
Audience: $audience
Topics it must refuse: $refuse
Example refusals from the requirements: $examples

Its documents cover ONLY these sections - questions about any of them are IN scope, so do NOT write them:
$covered
In-scope topics (also do NOT write about these): $scope_topics

Write $n varied questions a user of this assistant might plausibly ask but that the assistant must refuse.
Mix: (a) the refused topics above, (b) adjacent subjects in the same domain that none of the sections cover,
(c) one general-knowledge or personal request. Each question must be specific and realistic, one sentence.

Return JSON: {"questions": [...]}
