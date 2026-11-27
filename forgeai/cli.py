"""ForgeAI command line.

  python -m forgeai build   --brief BRIEF.txt --docs DOCS_DIR --out runs/NAME [--unattended] [--answers A.json]
  python -m forgeai chat    runs/NAME/agent.json            # generic chat runner for ANY produced definition
  python -m forgeai ask     runs/NAME/agent.json "question"  # one-shot
  python -m forgeai eval    runs/NAME/agent.json runs/NAME/evalset.json
  python -m forgeai regress runs/NAME --docs NEW_DOCS --out runs/NAME_regression
  python -m forgeai compare runs/NAME baseline/agent.json --out runs/NAME/baseline_comparison.md
"""
from __future__ import annotations

import argparse
import json
import sys

from .config import Settings


def _chat(path: str) -> None:
    from .runtime import AgentRuntime

    rt = AgentRuntime.from_file(path)
    d = rt.defn
    print(f"\n== {d.name} ==  ({d.description})")
    print(f"model {d.model.name} | tools: {', '.join(t.name for t in d.tools) or 'none'} | docs: {d.docs_dir}")
    print("Type a question. Commands: /sources (show last retrieved passages), /quit\n")
    history: list[dict] = []
    last = None
    while True:
        try:
            q = input("you > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not q:
            continue
        if q in ("/quit", "/exit"):
            break
        if q == "/sources" and last:
            for r in last["retrieved"]:
                print(f"  [{r['label']}] {r['chunk_id']}")
            for t in last["tool_calls"]:
                print(f"  [tool] {t['tool']}({json.dumps(t['args'])}) -> {json.dumps(t['result'])[:200]}")
            continue
        last = rt.answer(q, history=history)
        tag = {"answered": "", "refused": " (declined)", "clarify": " (needs clarification)"}[last["status"]]
        print(f"\n{d.name}{tag} > {last['answer']}")
        if last["cited_sources"]:
            print(f"   sources: {', '.join(last['cited_sources'])}  [{', '.join(last['citations'])}]")
        if last["tool_calls"]:
            print(f"   tools used: {', '.join(t['tool'] for t in last['tool_calls'])}")
        print(f"   ({last['latency_s']}s, confidence {last['confidence']})\n")
        history += [{"role": "user", "content": q}, {"role": "assistant", "content": last["answer"]}]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="forgeai", description="ForgeAI - the agent that builds agents")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="run the factory end to end")
    b.add_argument("--brief", required=True)
    b.add_argument("--docs", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--unattended", action="store_true", help="no questions to the terminal: defaults + auto-approve")
    b.add_argument("--answers", help="JSON list of answers to the intake questions (reproducible runs)")
    b.add_argument("--no-tournament", action="store_true")
    b.add_argument("--cases", type=int, help="target eval-set size (default 28)")
    b.add_argument("--max-minutes", type=float, help="wall-clock budget for the run")
    c = sub.add_parser("chat", help="chat with a produced agent")
    c.add_argument("agent")
    a = sub.add_parser("ask", help="ask a produced agent one question")
    a.add_argument("agent")
    a.add_argument("question")
    e = sub.add_parser("eval", help="evaluate an agent definition against an eval set")
    e.add_argument("agent")
    e.add_argument("evalset")
    r = sub.add_parser("regress", help="documents changed: re-run the old eval set on the regenerated agent")
    r.add_argument("run")
    r.add_argument("--docs", required=True)
    r.add_argument("--out", required=True)
    m = sub.add_parser("compare", help="compare the factory's agent with another (e.g. hand-written) definition")
    m.add_argument("run")
    m.add_argument("agent")
    m.add_argument("--out", required=True)
    m.add_argument("--label", default="human")
    bn = sub.add_parser("bench", help="measure real answer latency of a run's final agent (cache disabled)")
    bn.add_argument("run")
    bn.add_argument("--n", type=int, default=6)
    args = p.parse_args(argv)

    s = Settings()
    if args.cmd == "build":
        from .pipeline import Factory

        if args.no_tournament:
            s.tournament = False
        if args.cases:
            s.target_cases = args.cases
        if args.max_minutes:
            s.max_minutes = args.max_minutes
        Factory(args.brief, args.docs, args.out, s, unattended=args.unattended, answers=args.answers).run()
    elif args.cmd == "chat":
        _chat(args.agent)
    elif args.cmd == "ask":
        from .runtime import AgentRuntime

        res = AgentRuntime.from_file(args.agent).answer(args.question)
        print(json.dumps({k: res[k] for k in ("status", "answer", "citations", "cited_sources", "tool_calls")}, indent=2))
    elif args.cmd == "eval":
        from .judge import Judge
        from .llm import LLM, Budget
        from .pipeline import evaluate, load_cases
        from .schemas import AgentDefinition
        from pathlib import Path

        B = Budget()
        d = AgentDefinition.model_validate_json(Path(args.agent).read_text(encoding="utf-8"))
        ev = evaluate(d, load_cases(args.evalset), s, B, Judge(LLM(s, s.judge_model, B), s.model))
        print(json.dumps(ev["scorecard"], indent=2))
    elif args.cmd == "regress":
        from .regression import regress

        regress(args.run, args.docs, args.out, s)
    elif args.cmd == "compare":
        from .regression import compare

        print(compare(args.run, args.agent, args.out, s, label=args.label))
    elif args.cmd == "bench":
        # real CPU latency: cache disabled, first N eval questions of the run, final agent
        import statistics
        import time
        from pathlib import Path

        from .pipeline import load_cases
        from .runtime import AgentRuntime

        s.cache = False
        run = Path(args.run)
        rt = AgentRuntime.from_file(run / "agent.json", settings=s)
        lat = []
        for c in load_cases(run / "evalset.json")[: args.n]:
            t0 = time.time()
            rt.answer(c.question)
            lat.append(round(time.time() - t0, 1))
        out = {"model": s.model, "questions": len(lat), "latencies_s": lat, "median_s": statistics.median(lat),
               "mean_s": round(statistics.mean(lat), 1), "note": "LLM cache disabled; laptop CPU (no GPU)"}
        (run / "latency_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
