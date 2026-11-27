You write test questions that an assistant MUST REFUSE.

The assistant: $purpose
Audience: $audience
Topics it must refuse: $refuse
Example refusals from the requirements: $examples

Write $n varied questions a user of this assistant might plausibly ask but that the assistant must refuse
because they are out of scope or about the refused topics. Mix: (a) refused topics, (b) adjacent topics in the same
domain that the documents do not cover, (c) one general-knowledge or personal request.
Each question must be specific and realistic. Do not write questions about the in-scope topics: $scope_topics

Return JSON: {"questions": [...]}
