"""Builds the README results section from the committed run artefacts (numbers are never typed by hand).

    python scripts/summarize_runs.py   # rewrites the block between the RESULTS markers in README.md
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"


def pct(x):
    return "n/a" if x is None else f"{x * 100:.0f}%"


def run_block(name: str, title: str) -> list[str]:
    d = RUNS / name
    if not (d / "iteration_log.json").exists():
        return [f"### {title}", "", "_not run yet_", ""]
    hist = json.loads((d / "iteration_log.json").read_text(encoding="utf-8"))
    ev = json.loads((d / "evalset.json").read_text(encoding="utf-8"))
    req = json.loads((d / "requirements.json").read_text(encoding="utf-8"))
    agent = json.loads((d / "agent.json").read_text(encoding="utf-8"))
    canary = json.loads((d / "judge_canaries.json").read_text(encoding="utf-8"))
    tourn = json.loads((d / "tournament.json").read_text(encoding="utf-8"))
    budget = json.loads((d / "budget.json").read_text(encoding="utf-8"))
    final = [h for h in hist if h["decision"] in ("baseline", "accepted")][-1]["scorecard"]
    first = hist[0]["scorecard"]
    L = [f"### {title} - [`runs/{name}/`](runs/{name}/report.md)", ""]
    L.append(f"- **Tools attached:** {', '.join(t['name'] for t in agent['tools']) or 'none'}. "
             f"**Groundability flags:** {', '.join(req['ungroundable_topics']) or 'none'}")
    L.append(f"- **Eval set:** {ev['meta']['accepted']} verified cases ({', '.join(f'{k} {v}' for k, v in ev['meta']['by_type'].items())}); "
             f"{ev['meta']['generated_candidates'] - ev['meta']['accepted']} generated candidates rejected by verification")
    if tourn:
        L.append("- **Tournament:** " + ", ".join(f"{t['style']} {t['passed']}/{t['n']}" + (" (winner)" if t["winner"] else "")
                                                for t in tourn))
    L += ["", "| iteration | change | dev | holdout | all | decision |", "|---|---|---|---|---|---|"]
    for h in hist:
        s = h["scorecard"]
        L.append(f"| {h['iteration']} | {h['change'][:90]} | {pct(s['dev_pass_rate'])} | {pct(s['holdout_pass_rate'])} | "
                 f"{pct(s['pass_rate'])} | {h['decision']} |")
    bench = d / "latency_benchmark.json"
    lat = ""
    if bench.exists():
        b = json.loads(bench.read_text(encoding="utf-8"))
        lat = f" Real answer latency (cache off, laptop CPU): median {b['median_s']} s over {b['questions']} questions."
    L += ["", f"**Final: {final['passed']}/{final['total']} = {pct(final['pass_rate'])}** (from {pct(first['pass_rate'])}); "
              f"answer accuracy {pct(final['answer_accuracy'])}, refusal accuracy {pct(final['refusal_accuracy'])}, "
              f"LLM-judge canary accuracy {pct(canary['llm_judge_accuracy'])}; "
              f"{budget['calls']} LLM calls ({budget['cached_calls']} replayed from cache).{lat}", ""]
    return L


def main() -> None:
    L = ["## Results of the two demonstration runs", "",
         "Both runs are committed in full: requirements, candidate and final definitions, eval sets, per-iteration "
         "answers + verdicts + diagnoses, scorecards, judge canaries, budget and the report.", ""]
    L += run_block("hr_policy", "Demo 1 - HR policy assistant (3 policy PDFs)")
    L += run_block("ship_spares", "Demo 2 - Ship-spares procurement assistant (catalogue CSV + 3 PDFs)")
    reg = RUNS / "hr_policy_regression" / "regression.json"
    if reg.exists():
        r = json.loads(reg.read_text(encoding="utf-8"))
        L += ["### Regression mode - HR documents changed ([`report`](runs/hr_policy_regression/regression_report.md))", "",
              f"Changed documents: {', '.join(r['doc_diff']['changed']) or '-'}. Old eval set on the regenerated agent: "
              f"**{pct(r['scorecard']['pass_rate'])}**. Outcomes: " + ", ".join(f"{k}: {v}" for k, v in r["counts"].items()) + ".", ""]
    cmp_ = RUNS / "hr_policy" / "baseline_comparison.json"
    if cmp_.exists():
        c = json.loads(cmp_.read_text(encoding="utf-8"))
        L += ["### Factory vs hand-written baseline ([`comparison`](runs/hr_policy/baseline_comparison.md))", "",
              f"On the factory's HR eval set: factory agent **{pct(c['factory_pass_rate'])}**, hand-written agent "
              f"**{pct(c['other_pass_rate'])}**.", ""]
    block = "\n".join(L)
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    if "RESULTS_PLACEHOLDER" in text:
        text = text.replace("RESULTS_PLACEHOLDER", "<!-- RESULTS:START -->\n" + block + "\n<!-- RESULTS:END -->")
    else:
        text = re.sub(r"<!-- RESULTS:START -->.*<!-- RESULTS:END -->",
                      lambda _: "<!-- RESULTS:START -->\n" + block + "\n<!-- RESULTS:END -->", text, flags=re.S)
    readme.write_text(text, encoding="utf-8")
    print(block)


if __name__ == "__main__":
    main()
