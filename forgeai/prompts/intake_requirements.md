You are writing the requirements document for an AI assistant that will be built automatically.

BRIEF:
"""$brief"""

INTERVIEW (questions asked to the requester and their answers):
$interview

DOCUMENT FOLDER INVENTORY:
$inventory

Write requirements that are faithful to the brief and interview. Rules:
- The assistant always answers ONLY from its documents (and tools); it never gives "generic" answers from general
  knowledge. Answers marked UNCONFIRMED DEFAULT are guesses: they must never widen the scope beyond the brief or
  contradict this rule - record them under assumptions.
- must_answer_topics: 4-10 concrete topics the users will ask about that the brief requires. Name each topic
  in a few words (e.g. "annual leave entitlement", "part price lookup"). Include EVERY topic the brief explicitly
  asks for, even if you suspect the documents do not cover it - a later check verifies coverage.
- must_refuse_topics: 3-8 concrete topics the assistant must refuse (out of the brief's scope, or risky: e.g.
  legal advice, personal data of others, topics belonging to other departments, general chit-chat).
- out_of_scope_examples: 3-5 example user questions that must be refused.
- needs: capabilities beyond answering questions from documents that the BRIEF EXPLICITLY asks for (for example
  computing something, looking up records, knowing the current date, fetching live external data, accessing a
  personal account). Use the brief's own words. Empty list if the brief asks for nothing beyond document Q&A.
- tone: one sentence (register, length, formatting).
- assumptions: decisions you made that the requester did not state.
- agent_name: short, descriptive, no spaces (e.g. "ShoreHR-Assistant").

Return JSON with keys: agent_name, purpose, scope, audience, tone, must_answer_topics, must_refuse_topics,
out_of_scope_examples, assumptions, needs.
