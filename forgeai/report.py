"""Stage 7: the honest report. Numbers come with their sample size, a confidence interval,
the dev/holdout gap (overfitting check), the judge's measured reliability and every failure left."""
from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

CATEGORY_EXPLAIN = {
    "retrieval_miss": "the passage holding the answer never reached the agent (retrieval ranked it too low or chunking split it)",
    "hallucination": "the agent stated things its sources do not support",
    "wrong_refusal": "the evidence was in the agent's context, yet it refused or asked for clarification",
    "prompt_defect": "the agent had what it needed but did not follow the instructions (scope, facts, citations, tools, format)",
}


def wilson(p: float | None, n: int, z: float = 1.96) -> str:
    if p is None or n == 0:
        return "n/a"
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return f"{max(0, centre - half) * 100:.0f}-{min(1, centre + half) * 100:.0f}%"


def pct(x) -> str:
    return "n/a" if x is None else f"{x * 100:.0f}%"


def write_report(out: Path, req, defn, cases, meta, tool_audit, tournament, history, ev, final_diags, canary,
                 stop_reason, budget, settings) -> None:
    sc = ev["scorecard"]
    n_dev = sum(c.split == "dev" for c in cases)
    n_hold = len(cases) - n_dev
    first = history[0]["scorecard"]
    L: list[str] = []
    A = L.append
    A(f"# ForgeAI run report - {defn.name}\n")
    A(f"> {req.purpose}\n")
    A("## 1. Headline\n")
    A(f"**Final pass rate: {sc['passed']}/{sc['total']} = {pct(sc['pass_rate'])}** "
      f"(95% CI {wilson(sc['pass_rate'], sc['total'])}). Started at {pct(first['pass_rate'])} before optimisation.\n")
    A("| split | n | iteration 0 | final | 95% CI (final) |\n|---|---|---|---|---|")
    A(f"| dev (used by the optimiser) | {n_dev} | {pct(first['dev_pass_rate'])} | {pct(sc['dev_pass_rate'])} | {wilson(sc['dev_pass_rate'], n_dev)} |")
    A(f"| holdout (never seen by the optimiser) | {n_hold} | {pct(first['holdout_pass_rate'])} | {pct(sc['holdout_pass_rate'])} | {wilson(sc['holdout_pass_rate'], n_hold)} |")
    A(f"| all | {len(cases)} | {pct(first['pass_rate'])} | {pct(sc['pass_rate'])} | {wilson(sc['pass_rate'], len(cases))} |\n")
    dg = (sc["dev_pass_rate"] or 0) - (first["dev_pass_rate"] or 0)
    hg = (sc["holdout_pass_rate"] or 0) - (first["holdout_pass_rate"] or 0) if n_hold else None
    if hg is not None:
        verdict = ("holdout improved with dev - fixes generalise" if hg > 0 else
                   "holdout did not move - dev gains may be partly overfitting to dev cases" if dg > 0 and hg == 0 else
                   "holdout dropped while dev rose - signs of overfitting" if dg > 0 and hg < 0 else
                   "no optimisation gain on either split")
        A(f"**Overfitting check:** dev {dg * 100:+.0f} pts, holdout {hg * 100:+.0f} pts -> {verdict}.\n")
    A(f"Other metrics (final): answer accuracy {pct(sc['answer_accuracy'])}, refusal accuracy {pct(sc['refusal_accuracy'])}, "
      f"grounded replies {pct(sc['grounded_rate'])}, correct source cited {pct(sc['citation_source_accuracy'])}, "
      f"wrong refusals {sc['wrong_refusals']}, missed refusals {sc['missed_refusals']}, " +
      (f"mean latency {sc['avg_latency_s']}s/question on CPU (over {sc.get('fresh_answers')} freshly computed answers).\n"
       if sc.get("avg_latency_s") is not None else
       "latency n/a: every final answer was replayed from the LLM cache of an identical earlier run, so timing it "
       "would be meaningless (see section 10).\n"))
    A(f"**How far to trust this number:** {len(cases)} auto-generated cases is a small sample - the confidence interval "
      f"above is the honest error bar. The judge's own measured accuracy on canaries is "
      f"{pct(canary.get('llm_judge_accuracy'))} (section 8); most verdicts are deterministic and do not depend on it.\n")

    A("## 2. The agent that was built\n")
    A(f"- Definition: [`agent.json`](agent.json) (style **{defn.prompt.style}**, model `{defn.model.name}`, "
      f"temperature {defn.model.temperature})")
    A(f"- Retrieval: {defn.retrieval.mode}, chunk {defn.retrieval.chunk_size} words / overlap {defn.retrieval.chunk_overlap}, "
      f"top_k {defn.retrieval.top_k}, query expansion {'on' if defn.retrieval.query_expansion else 'off'}  \n  _why:_ {defn.retrieval.rationale}")
    A(f"- Tools attached: {', '.join(f'`{t.name}`' for t in defn.tools) or '**none**'}")
    for row in tool_audit:
        A(f"  - `{row['tool']}` ({row['proposed_by']}): {row['verdict']}" + (f" - signals {row.get('signals')}" if row.get("signals") else ""))
    A(f"- Output contract: JSON `{{status, answer, citations, confidence}}`, <= {defn.output_contract.max_words} words, "
      f"citations required when answering")
    A(f"- Prompt rules added by the optimiser: {len(defn.prompt.rules)}")
    for r in defn.prompt.rules:
        A(f"  - {r}")
    A("")

    A("## 3. Requirements and groundability\n")
    A(f"Full document: [`requirements.md`](requirements.md). Approved by: {req.approved_by}.\n")
    A("| topic | documents support it? | evidence |\n|---|---|---|")
    for g in req.groundability:
        A(f"| {g.topic} | {g.status} | {', '.join(g.evidence_docs) or '-'}{' (quote verified)' if g.verified_quote else ''} |")
    if req.groundability_flagged:
        A(f"\n**Flagged:** the brief asks for {', '.join(repr(t) for t in req.ungroundable_topics)}, which the documents "
          "cannot support. The agent was generated to refuse these instead of guessing, and the eval set tests that it does.\n")
    else:
        A("\nNo groundability gaps found.\n")

    A("## 4. The generated eval set\n")
    A(f"[`evalset.json`](evalset.json): {meta['accepted']} cases accepted out of {meta['generated_candidates']} generated "
      f"by `{settings.model}` from the documents (prompts in `forgeai/prompts/evalgen_*.md`).\n")
    A("| type | n |\n|---|---|")
    for t, n in sorted(meta["by_type"].items()):
        A(f"| {t} | {n} |")
    A("\n**Generator self-check** - candidates rejected before they could become tests:\n")
    for r, n in sorted(meta["rejected"].items(), key=lambda kv: -kv[1]):
        A(f"- {n} x {r}")
    if not meta["rejected"]:
        A("- none")
    A("")

    if tournament:
        A("## 5. Prompt tournament\n")
        A("Three candidate system prompts (different styles, same requirements, tools and retrieval) were scored "
          "on the dev split; the winner went on to optimisation.\n")
        A("| style | dev pass | answer acc. | refusal acc. | hallucinating replies | latency (fresh answers) | |\n|---|---|---|---|---|---|---|")
        for t in tournament:
            lat = f"{t['avg_latency_s']}s" if t["avg_latency_s"] is not None else "cached"
            A(f"| {t['style']} | {t['passed']}/{t['n']} | {pct(t['answer_accuracy'])} | {pct(t['refusal_accuracy'])} | "
              f"{t['hallucinations']} | {lat} | {'**winner**' if t['winner'] else ''} |")
        A("")

    A("## 6. Iteration scorecard (critic -> optimiser loop)\n")
    A("| it | category targeted | change | dev | holdout | all | fixed | newly broken | decision |\n|---|---|---|---|---|---|---|---|---|")
    for h in history:
        s = h["scorecard"]
        A(f"| {h['iteration']} | {h.get('category', '-')} | {h['change'][:110]} | {pct(s['dev_pass_rate'])} | "
          f"{pct(s['holdout_pass_rate'])} | {pct(s['pass_rate'])} | {', '.join(h.get('fixed', [])) or '-'} | "
          f"{', '.join(h.get('newly_broken', [])) or '-'} | {h['decision']} |")
    A(f"\nFailure categories per iteration (dev split): " +
      "; ".join(f"it{h['iteration']}: {h['failures_by_category']}" for h in history))
    A(f"\n**Why the loop stopped:** {stop_reason}.\n")
    A("Full per-case answers, verdicts and diagnoses for every iteration are in `iterations/iter_*/`.\n")

    A("## 7. What still fails, and why\n")
    by_type = sc["by_type"]
    A("| case type | pass rate | n |\n|---|---|---|")
    for t, v in by_type.items():
        A(f"| {t} | {pct(v['pass_rate'])} | {v['n']} |")
    A("")
    if not final_diags:
        A("No failing cases. Treat this with suspicion: see the limitations in section 9.\n")
    groups = defaultdict(list)
    for d in final_diags:
        groups[d["category"]].append(d)
    qmap = {c.id: c for c in cases}
    for cat, ds in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        A(f"### {cat} - {len(ds)} case(s)\n")
        A(f"_{CATEGORY_EXPLAIN[cat]}._\n")
        for d in ds:
            c = qmap[d["id"]]
            rank = (f"; evidence first appears at retrieval rank {d['evidence_rank']}" if d["evidence_rank"] else
                    "; evidence not in the top 40 retrieved chunks" if d["evidence_in_context"] is False else "")
            A(f"- **{d['id']}** ({c.type}, {c.split}) - {d['detail']}{rank}.  \n"
              f"  Q: _{c.question}_  \n  Judge: {d['reasons'] or '-'}  \n  Reply: \"{d['reply_excerpt']}\"")
        A("")
    cats = Counter(d["category"] for d in final_diags)
    if cats:
        top = cats.most_common(1)[0][0]
        nxt = {"retrieval_miss": "better retrieval for this corpus (re-ranking, larger embedding model, table-aware search)",
               "hallucination": "a stronger agent model, or a post-hoc claim verifier that strips unsupported sentences",
               "wrong_refusal": "a calibrated answerability check rather than leaving the decision to a 3B model",
               "prompt_defect": "a larger agent model; 3B models follow multi-rule prompts inconsistently"}[top]
        A(f"**Biggest remaining lever:** {top} ({cats[top]} case(s)) -> {nxt}.\n")

    A("## 8. Can the judge be trusted?\n")
    A(f"- Judge model `{canary['judge_model']}` vs agent model `{defn.model.name}`: "
      + ("**same family - self-preference risk, interpret with care**" if canary["same_family_as_agent"]
         else "different families (self-preference defence)"))
    A("- Deterministic checks decide first: refusal status, numbers in facts, token overlap, invented numbers, citations "
      "validated against what was actually retrieved, tool calls. The LLM judge is consulted only where text matching "
      "is inconclusive, and only with atomic yes/no questions (verbosity-bias defence).")
    A(f"- Position-bias defence: each LLM fact verdict is asked twice with the options swapped; "
      f"{canary['position_bias_inconsistencies']} of {canary['llm_fact_checks']} LLM fact checks disagreed with themselves "
      "and were counted as NOT passed.")
    A(f"- Canaries (known-good reply vs. long, confident, wrong reply): LLM-judge accuracy **{pct(canary['llm_judge_accuracy'])}**.")
    for p in canary["probes"]:
        A(f"  - {p['case']}: gold accepted={p['gold_accepted']}, padded wrong rejected={p['padded_wrong_rejected']}")
    A("")

    A("## 9. Limitations and threats to validity\n")
    A(f"- The eval set is generated by `{settings.model}`, the same model family as the agent. Questions it writes may be "
      "systematically easier for its own family. Verification guarantees each test is *correct*, not that it is *representative*.")
    A("- Expected facts are short spans chosen by the generator; a correct answer phrased very differently can be "
      "marked wrong (false negatives), so the score errs on the strict side.")
    A(f"- {len(cases)} cases: one case is {100 / max(1, len(cases)):.1f} pts. Differences smaller than the confidence "
      "interval are noise.")
    A("- The optimiser only adjusts retrieval parameters and appends prompt rules. It cannot fix model-capability limits.")
    A("- Everything runs on a 3B model on CPU. Latency figures are for that setup.\n")

    A("## 10. Budget\n")
    A(f"{budget['calls']} LLM calls, of which **{budget['cached_calls']} were replayed from the on-disk LLM cache** "
      "(identical prompt + model + parameters from an earlier run; temperature 0 and fixed seeds make them reproducible). "
      f"Freshly computed in this run: {budget['total_tokens']:,} tokens ({budget['prompt_tokens']:,} prompt / "
      f"{budget['completion_tokens']:,} completion), {budget['llm_seconds'] / 60:.1f} min of LLM time; wall-clock "
      f"{budget['wall_seconds'] / 60:.1f} min (budget {budget['max_tokens']:,} tokens / {budget['max_seconds'] / 60:.0f} min). "
      "Token and time figures below therefore cover fresh calls only; a cold run of this factory on a laptop CPU "
      "takes 1-2 hours.\n")
    A("| stage | calls | of which cached | fresh prompt tok | fresh completion tok | fresh LLM seconds |\n|---|---|---|---|---|---|")
    for st, v in sorted(budget["by_stage"].items()):
        A(f"| {st} | {v['calls']} | {v['cached']} | {v['prompt_tokens']:,} | {v['completion_tokens']:,} | {v['seconds']:.0f} |")
    (out / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
