# ForgeAI - the agent that builds agents

ForgeAI takes a **one-paragraph brief** and a **folder of documents**, and runs unattended to produce a **working,
tested agent**. The agent comes with a system prompt, retrieval configuration, tool selection, an output contract and an
auto-generated evaluation set. ForgeAI then improves the agent until the evals pass or the budget runs out, and hands
back an **honest quality report**.

Every stage runs on **small open models on a laptop CPU**: `qwen2.5:3b` builds and powers the agent, `llama3.2:3b`
judges, and `nomic-embed-text` handles embeddings, all via Ollama. The design principle is the one in the
assignment: **distrust the pipeline and build the checks that catch it lying.**

```
brief + docs
   |
   v
[1 Intake interviewer] --(<=5 questions, CLI / web / unattended defaults)--> requirements.md
   |
[2 Groundability guard] -- every must-answer topic checked against the docs, evidence quote verified verbatim;
   |                       gaps (e.g. "tell me my salary") become explicit refusals.  [human checkpoint: approve / edit]
   v
[3 Agent generator] -- retrieval params from a corpus profile; tools proposed by LLM, disposed by rules;
   |                   3 candidate system prompts (strict / conversational / stepwise); JSON output contract
   v
[4 Eval generator] -- >=20 cases FROM THE DOCUMENTS: answerable, multi-doc, ambiguous, out-of-scope,
   |                  ungroundable, tool cases. Every case verified (quote verbatim, facts in source, no answer
   |                  leakage, refusals truly unanswerable). 70/30 dev/holdout split.
   v
[5 Prompt tournament] -- candidates scored on dev; winner proceeds
   v
[6 Judge -> Critic -> Optimiser] x <=3 -- deterministic checks + defended LLM judge; failures classified
   |                                     (retrieval miss / hallucination / wrong refusal / prompt defect) from
   |                                     verifiable evidence; ONE targeted fix per iteration; accept or roll back
   v                                     on the dev score; early stop when an iteration stops paying for itself
[7 Honest report] -- scorecard per iteration, dev vs holdout, 95% CIs, judge canaries, every remaining failure + why
   v
agent.json  -->  [8 Generic runner: CLI chat / web chat]  loads ANY produced definition
```

## Quick start

```bash
# 1. models (one-off, ~4.5 GB)
#    install Ollama from https://ollama.com, then:
ollama pull qwen2.5:3b && ollama pull llama3.2:3b && ollama pull nomic-embed-text

# 2. python deps
python -m venv .venv && .venv/Scripts/activate        # (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt

# 3. run the factory on any brief + folder (this is the review-day command)
python -m forgeai build --brief path/to/brief.txt --docs path/to/folder --out runs/new_agent --unattended

# 4. talk to what it built
python -m forgeai chat runs/new_agent/agent.json

# web UI (factory with interview + human checkpoint, run reports, chat)
streamlit run app.py
```

### Review day (unseen brief + folder, unattended)

```bash
python -m forgeai build --brief their_brief.txt --docs their_folder/ --out runs/review --unattended
python -m forgeai chat runs/review/agent.json          # the agent it built
# hand-back: runs/review/report.md (+ requirements.md, agent.json, evalset.json, iterations/)
```

Any mix of PDF / TXT / MD / CSV / TSV / DOCX / HTML / JSON works. A cold run on a laptop CPU takes 1-2 hours;
`--no-tournament --cases 22` roughly halves that, and `FORGE_MAX_MINUTES=60` enforces a hard budget (the
optimiser stops early and the report says so). Nothing in the pipeline is specific to the two demos. The tests use
an LLM stub that proposes every tool, to check that tool selection holds against an adversarial model.

Without `--unattended`, the factory asks its clarifying questions in the terminal. It then shows the
requirements for approval or editing, which is the human checkpoint. `--answers answers.json` replays scripted answers.

Other commands:

| command | what it does |
|---|---|
| `python -m forgeai ask AGENT.json "question"` | one-shot question, JSON output with citations + tool calls |
| `python -m forgeai eval AGENT.json EVALSET.json` | score any definition against any eval set |
| `python -m forgeai regress runs/X --docs NEW_DOCS --out runs/X_regression` | documents changed: rebuild the agent, re-run the old eval set, report what broke |
| `python -m forgeai compare runs/X OTHER_AGENT.json --out cmp.md` | factory agent vs another definition (e.g. hand-written) on the same evals |
| `python scripts/build_demo_assets.py` | rebuild the demo PDFs / CSV from their committed sources |
| `pytest tests` | unit tests for the deterministic trust layer |

Configuration is via environment variables (`forgeai/config.py`). Examples: `FORGE_MODEL`, `FORGE_JUDGE_MODEL`,
`FORGE_MAX_MINUTES` / `FORGE_MAX_TOKENS` (run budget), `FORGE_TARGET_CASES`, and `FORGE_BACKEND=openai` with
`FORGE_OPENAI_BASE_URL` for any OpenAI-compatible server hosting an open model.

## How each requirement is met

| # | requirement | where | how |
|---|---|---|---|
| 1 | Intake interviewer | `forgeai/intake.py`, `prompts/intake_*.md` | Reads the brief plus a deterministic inventory of the folder (sections, table columns). Asks <= 5 questions, a hard cap in code. Each question carries a proposed default for unattended runs. Writes `requirements.json` / `.md` (scope, audience, tone, must-answer, must-refuse, assumptions). Unconfirmed defaults are marked and may not widen scope. |
| 2 | Groundability guard | `intake.groundability_guard` | Retrieves evidence for every must-answer topic. The LLM grades it supported / partial / unsupported **and must quote**. The quote is verified verbatim against the passages, and a "supported" verdict with no real quote is downgraded. Requested capabilities that no tool or document provides are flagged. Gaps are moved to refusal topics *before* generation, so the agent cannot hallucinate them away. |
| 3 | Agent generator | `forgeai/generator.py`, `schemas.AgentDefinition` | Declarative JSON: persona + scope/refusal lists + rules, retrieval config (chunk size from paragraph-length profile, top_k from corpus size, hybrid BM25+dense), tools, output contract. **Tools:** the LLM proposes with evidence, then rules dispose: a tool is attached only if the requester's own words call for it and its preconditions hold (e.g. `csv_lookup` needs a table). |
| 4 | Eval generator | `forgeai/evalgen.py`, `prompts/evalgen_*.md` | A pool of single-passage QAs is generated from the documents (round-robin over documents, preambles skipped). Key facts are the **short answer span** copied from the passage. From this pool: **answerable**; **multi-doc** (two verified QAs from different documents merged into one question); **ambiguous** (vague rewrite); **scenario** (the user describes their own situation); **false premise** (the user asserts a wrong value, *perturbed in code*, and the agent must correct it); **out-of-scope** and **ungroundable** refusals; **tool** cases (calculator totals computed in code from sampled rows, catalogue lookups, live-tool probes). **Every case is verified**: quote verbatim in its source, facts in the source with exact numbers, no answer leakage, no near-duplicates, and an **audit by a second model family** (llama) of fact relevance and rewrite meaning drift. Should-refuse questions are discarded only if **both** models find verified support for them. Every rejection is counted in the report. |
| 5 | Judge | `forgeai/judge.py`, `prompts/judge_*.md` | Deterministic first: refusal status, fact matching with exact numbers, invented-number detection, citations validated against what was actually retrieved, tool use. The LLM judge (a different model family) is used only when text matching is inconclusive, and only for atomic yes/no questions. **Position bias:** every verdict is asked twice with options swapped, and disagreement counts as a fail. **Verbosity bias:** no holistic scoring, plus padded-wrong-answer canaries. **Self-preference:** a different family, blind to agent version. **Canaries** measure the judge's own accuracy every run. |
| 6 | Critic-optimiser loop | `forgeai/critic.py`, `pipeline.py` | Failures are classified from verifiable evidence: was the evidence sentence in the agent's context? at what retrieval rank? unsupported claims? This yields retrieval miss / hallucination / wrong refusal / prompt defect. One **targeted** fix per iteration from a per-category ladder (e.g. raise top_k when evidence ranks just outside it, query expansion when it's not findable, a grounding rule plus temperature 0 for hallucinations). LLM-written prompt rules must pass a **leakage guard**, which blocks rules containing expected-answer numbers or terms. Each fix is accepted only if the dev score improves, otherwise it is rolled back. Max 3 iterations, all logged with before/after, fixed and broken cases. |
| 7 | Honest reporting | `forgeai/report.py` -> `runs/*/report.md` | Final score with **95% Wilson CI**, a **dev vs holdout** overfitting check (the optimiser never sees the holdout), per-type rates, every remaining failure with its category, evidence rank and the agent's reply, measured judge reliability, limitations, and budget. |
| 8 | Runnable product | `forgeai/runtime.py`, `cli.py chat`, `app.py` | One generic runtime renders any definition's prompt, builds its index, runs the tool loop, enforces the JSON contract and validates citations. |
| 9 | Two demonstrations | `runs/hr_policy/`, `runs/ship_spares/` | Full artifacts committed (see below). |

### Stretch goals

| goal | where |
|---|---|
| Prompt tournament | 3 candidate system prompts scored on dev; table in each `report.md` (`tournament.json`) |
| Budget enforcement | token + wall-clock budget per run (`Budget` in `llm.py`); stops when the next eval pass doesn't fit, when an accepted fix gains < 3 pts, or after two failed fixes; per-stage token/latency in `budget.json` |
| Human checkpoint | CLI approve / edit (opens `requirements.json` in an editor, re-runs the guard if topics changed) and the web UI's editable requirements step |
| Factory vs human baseline | `baseline/hr_policy_human_agent.json` (a hand-tuned definition, not produced by the factory) vs the factory agent on the factory's eval set -> `runs/hr_policy/baseline_comparison.md` |
| Regression mode | `forgeai regress`; demo: HR documents edited (`demos/hr_policy/docs_v2`) -> `runs/hr_policy_regression/regression_report.md` separates **stale tests** (evidence changed) from **real regressions** |
| Web UI | `app.py` (Streamlit): factory with interview + checkpoint + live log, run reports, chat |
| Hosting | The UI runs on any free tier. A hosted copy needs an LLM endpoint, because free CPU tiers can't run Ollama models at a useful speed: set `FORGE_BACKEND=openai`, `FORGE_OPENAI_BASE_URL` and `FORGE_OPENAI_API_KEY` to any OpenAI-compatible server hosting open models, and `FORGE_MODEL` / `FORGE_JUDGE_MODEL` to two different model families |

## What auditing the runs uncovered

The score was never taken at face value. After each run, every answer was read next to its verdict. Each problem
found became a check in the pipeline, usually with a regression test. The details are in [DESIGN.md](DESIGN.md).

- **The factory attached a weather tool to the HR agent.** The 3B model had copied "live weather" from an example in
  a prompt. Now only the requester's own words can justify a tool, and a test runs tool selection against an LLM
  stub that proposes every tool.
- **A 6/18 score was a judge bug, not an agent bug.** The citation validator rejected `"S1 > 5.1"`.
- **A later 27/27 was real but meaningless**, because the eval set was too easy. Adding false-premise and scenario
  cases (wrong values perturbed in code) turned it into a believable score with real failures.
- **A correct calculator answer was marked wrong** ("$9,910.20" vs "9,910.2"). Numbers are now compared by value.
- **Regression mode caught the groundability guard being fooled.** Two models agreed that "salary this month" was
  supported, by quoting an allowance "paid through payroll". An LLM quote audit was tried and *rejected after
  calibration* (2/10 and 4/10 on known pairs), and was replaced by a deterministic corpus-term check.
- **The optimiser's textbook fixes made things worse.** Raising top_k and adding query expansion both lowered the
  dev score with a 3B agent. They were rolled back automatically, and the loop stopped early.

<!-- RESULTS:START -->
## Results of the two demonstration runs

Both runs are committed in full: requirements, candidate and final definitions, eval sets, per-iteration answers + verdicts + diagnoses, scorecards, judge canaries, budget and the report.

### Demo 1 - HR policy assistant (3 policy PDFs) - [`runs/hr_policy/`](runs/hr_policy/report.md)

- **Tools attached:** none. **Groundability flags:** salary for current month, pending leave requests status, The assistant should be able to look up the status of pending leave requests for the shore staff.
- **Eval set:** 26 verified cases (answerable 10, false_premise 1, ambiguous 1, scenario 2, multi_doc 3, out_of_scope 4, ungroundable 5); 37 generated candidates rejected by verification
- **Tournament:** strict 19/19 (winner), conversational 18/19, stepwise 19/19

| iteration | change | dev | holdout | all | decision |
|---|---|---|---|---|---|
| 0 | initial generated agent (tournament winner: strict) | 100% | 86% | 96% | baseline |

**Final: 25/26 = 96%** (from 96%); answer accuracy 94%, refusal accuracy 100%, LLM-judge canary accuracy 88%; 262 LLM calls (262 replayed from cache). Real answer latency (cache off, laptop CPU): median 8.95 s over 6 questions.

### Demo 2 - Ship-spares procurement assistant (catalogue CSV + 3 PDFs) - [`runs/ship_spares/`](runs/ship_spares/report.md)

- **Tools attached:** csv_lookup, calculator, current_date. **Groundability flags:** none
- **Eval set:** 25 verified cases (answerable 11, ambiguous 2, multi_doc 3, out_of_scope 4, tool 5); 45 generated candidates rejected by verification
- **Tournament:** strict 15/18, conversational 17/18 (winner), stepwise 16/18

| iteration | change | dev | holdout | all | decision |
|---|---|---|---|---|---|
| 0 | initial generated agent (tournament winner: conversational) | 94% | 100% | 96% | baseline |
| 1 | retrieval.top_k 7 -> 9 | 89% | 100% | 92% | reverted |
| 2 | retrieval.query_expansion off -> on | 83% | 100% | 88% | reverted |

**Final: 24/25 = 96%** (from 96%); answer accuracy 95%, refusal accuracy 100%, LLM-judge canary accuracy 88%; 608 LLM calls (608 replayed from cache). Real answer latency (cache off, laptop CPU): median 19.85 s over 6 questions.

### Regression mode - HR documents changed ([`report`](runs/hr_policy_regression/regression_report.md))

Changed documents: leave_policy.pdf, remote_work_and_conduct.pdf, travel_expense_policy.pdf. Old eval set on the regenerated agent: **81%**. Outcomes: REGRESSION: 3, now passing: 1, STALE TEST - evidence no longer in documents (expected break): 2, still passing: 20.

### Factory vs hand-written baseline ([`comparison`](runs/hr_policy/baseline_comparison.md))

On the factory's HR eval set: factory agent **96%**, hand-written agent **88%**.

<!-- RESULTS:END -->

## Repository layout

```
forgeai/            the factory
  intake.py         interviewer, requirements, groundability guard, human checkpoint
  generator.py      retrieval/tool selection, candidate prompts, agent definition
  evalgen.py        eval-set generation + verification
  judge.py          deterministic + defended LLM judge, canaries, scorecard
  critic.py         failure classification + targeted optimiser + leakage guard
  pipeline.py       orchestration, budget, iteration log
  report.py         honest report
  runtime.py        generic agent runtime (used by chat, evals, UI)
  regression.py     regression mode + baseline comparison
  retrieval.py docs.py tools.py llm.py textutil.py schemas.py config.py
  prompts/*.md      EVERY prompt the factory uses (generation prompts committed as required)
demos/              two briefs + document folders (+ sources, synthesis prompts in SYNTHESIS.md)
runs/               complete artifacts of the demo runs
baseline/           hand-written human baseline agent
scripts/            demo-asset builder
tests/              unit tests for the deterministic layer
app.py              Streamlit UI
```
