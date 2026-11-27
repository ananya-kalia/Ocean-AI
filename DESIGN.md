# ForgeAI - design notes

The challenge in this assignment is **orchestration under uncertainty**. Every stage is a 3B model that will
sometimes return malformed JSON, invent a "verbatim" quote, write a test whose answer is in the question, call a
refusable question answerable, or rate a long confident wrong answer as correct. ForgeAI's answer: **the model proposes,
code disposes.** Wherever a model output can be checked against something the pipeline can verify, it is checked.

## Where the pipeline could lie, and the check that catches it

| failure of a small model | check | where |
|---|---|---|
| Malformed / partial JSON | Ollama schema-constrained decoding + pydantic validation + bounded repair loop | `llm.structured` |
| Interviewer asks 9 questions | hard cap of 5 in code | `intake.interview` |
| Unattended default answers that widen scope ("give a generic answer") | defaults marked UNCONFIRMED; requirements prompt forbids them widening scope; agent prompt invariants always restrict answers to documents | `intake`, `runtime.render_system_prompt` |
| "Supported" topic with no real evidence | evidence quote must be found verbatim (numbers must match exactly) in the retrieved passages, otherwise downgraded | `intake.groundability_guard`, `textutil.quote_in_text` |
| Brief asks for something no doc/tool provides (salary, live status) | flagged at requirements stage, turned into refusal topics, and tested with `ungroundable` eval cases | `groundability_guard`, `evalgen.gen_refusals` |
| Attaching unnecessary tools (HR agent + weather) | LLM must justify with evidence; a tool survives only if the *requester's own words* (brief, stated needs, interview answers) match its signals and its preconditions hold | `generator.choose_tools` |
| Eval case with a hallucinated answer | evidence quote verbatim in source chunk; each key fact present in the chunk with exact numbers | `evalgen._qa_from_chunk` |
| Test that leaks its answer | rejected if all key facts appear in the question | same |
| "Out-of-scope" test the docs actually answer | retrieval + groundability check with verified quote; rejected if answerable | `evalgen._answerable_by_docs` |
| Key facts padded with details the question never asked (found in a real run: an internet-allowance question "requiring" that "equipment remains company property") | facts are the short answer span by construction; extra facts are removed when the auditor model (other family) consistently says the question doesn't ask for them | `evalgen._qa_from_chunk` |
| Rewrites that drift in meaning ("paid bereavement leave" became "unpaid leave"; a merged question lost "within 60 days") | auditor must not consistently reject the original fact for the rewritten / merged question | `evalgen.make_ambiguous/make_scenarios/make_multi` |
| A single 3B verifier "supports" anything by quoting a loosely related clause ("my salary this month" supported by the internet-allowance clause) | refusal cases are discarded only when BOTH models find verified support | `evalgen._answerable_by_docs` |
| Eval set too easy -> meaningless 100% (found in a real run) | edge cases with code-made ground truth: false-premise questions (wrong value perturbed in code; agent must correct it) and first-person scenario questions | `evalgen.make_false_premises/make_scenarios` |
| Citation validator rejecting valid citations like `"S1 > 5.1"` (found in a real run; it failed correct answers) | tolerant label extraction, unit-tested | `runtime._parse_citations` |
| Prompt-example leakage: model copied "live weather" from the requirements prompt into an HR agent's needs, and the generator attached a weather tool (found in a real run) | only the requester's own words (brief + answers they typed) can justify a tool; needs not grounded in the brief are dropped; regression test with an LLM that proposes every tool | `generator.choose_tools`, `tests/test_tool_selection.py` |
| Judge failing a correct calculator answer ("$9,910.20" vs fact "9,910.2": string mismatch fell through to the LLM judge, which said no) - found in a real run | numbers compared by value, words by token recall; a purely numeric fact is decided by value alone; unit-tested | `textutil.fact_in_text` |
| Groundability guard fooled by a real quote about a different subject: on the edited HR documents BOTH models "supported" *salary for current month* by quoting an allowance "paid through payroll" (found by regression mode) | (1) the second model's independent verdict is required; (2) a deterministic corpus check flags a topic when more than half of its key terms never appear anywhere in the documents (tool-backed topics exempt). An LLM *quote-relevance* audit was tried first and **rejected after calibration**: on 10 known topic/quote pairs llama3.2:3b scored 2/10 and qwen2.5:3b 4/10 | `intake.groundability_guard`, `tests/test_groundability.py` |
| Arithmetic ground truth from an LLM | totals computed in code from sampled catalogue rows | `evalgen.gen_tool_cases` |
| Judge position bias | every LLM verdict asked twice with options swapped; disagreement counts as a fail | `judge._llm_fact` |
| Judge verbosity bias | no holistic scores, only atomic per-fact / per-claim questions; canaries test padded wrong answers | `judge.fact_check`, `judge.canaries` |
| Judge self-preference | judge is a different model family (llama vs qwen), never told the agent version; warning if same family | `config`, `judge` |
| Judge accepts a different number | an LLM "yes" is overruled when the fact's numbers are absent and other numbers are stated | `judge.fact_check` |
| Judge itself drifting | known-good / known-bad canaries every run, measured accuracy published | `judge.canaries`, report section 8 |
| Agent cites sources it never saw | citations validated against the labels actually shown to it | `runtime.answer` |
| Mislabeled failure category | category derived from facts: was the evidence sentence in context? at which rank? unsupported claims? | `critic.classify` |
| Optimiser "fixes" a test by pasting the answer into the prompt | leakage guard rejects rules containing expected-answer numbers / terms | `critic.Optimizer.leaks` |
| Optimiser overfits | decisions use the dev split only; holdout reported separately; fixes that don't improve dev are rolled back | `pipeline`, report section 1 |
| A suspiciously good score | report gives sample size, Wilson CI, dev/holdout gap, judge accuracy, limitations | `report.py` |

## How these checks were found

Most rows in the table above were added after **auditing real runs by hand**: reading every answer next to its
verdict rather than trusting the score. Two examples:

- The first HR run scored 6/18. The cause turned out to be the citation validator, not the agent.
- A later run scored 27/27. The verdicts were all correct, but the eval set was too easy. Adding false-premise
  and scenario cases gave the eval set real failures, so the optimiser had something to work on (and sometimes
  correctly refused to "fix" them).

That loop is the point of the exercise: a pipeline built from small models must be checked against itself.

## Key decisions

- **Deterministic classification of failures** rather than asking an LLM "why did this fail?". The pipeline knows
  which passages the agent saw, so "retrieval miss" vs "wrong refusal" is a fact, not an opinion. The retrieval
  rank of the evidence picks between fixes: raise top_k when the evidence sits just outside it, query expansion
  when it isn't findable at all.
- **One targeted fix per iteration, accept-or-rollback.** Applying several fixes at once makes the change log unable
  to say which fix did what. With at most 3 iterations, attribution matters more than speed.
- **Declarative agent + one generic runtime.** Prompt text is rendered from structured fields (persona, scope,
  refusals, rules), so optimiser patches are visible diffs (`rules[]`, `retrieval.top_k`). The runner can load any
  definition, including the hand-written baseline.
- **Tool calls as a separate planning step.** A 3B model is more reliable choosing tools in one call and writing the
  answer in another than in an open-ended ReAct loop. There are at most 2 tool rounds, invented argument names are
  repaired, and tool results are shown to the answerer as citable `[T#]` evidence.
- **Hybrid retrieval by default.** BM25 handles part numbers and exact terms; embeddings handle paraphrase. They are
  fused with reciprocal-rank fusion. BM25 alone is the fallback when no embedding model is available.
- **Everything cached** (sqlite, keyed by model + messages + params, temperature 0, fixed seeds). Runs are reproducible,
  and repeated evaluations of unchanged definitions, such as the tournament winner at iteration 0, cost nothing.

## Known limitations

- The eval generator and the agent share a model family, so generated questions may be easier for that family than
  real user questions.
- Key-fact matching is strict: correct answers phrased very differently can fail. Scores err low rather than high.
- The optimiser's fix space is retrieval parameters and appended prompt rules. It cannot fix model-capability limits.
  The report says when that is the remaining lever.
- CPU inference: a full build with tournament takes 1-2 hours on a laptop. `--no-tournament` and `--cases 20` shorten it.
