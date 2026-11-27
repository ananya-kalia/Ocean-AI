"""The factory: brief + documents -> requirements -> agent -> evals -> judge -> critic/optimiser -> report."""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from .config import Settings, portable_path, resolve_path
from .critic import Optimizer, classify
from .docs import corpus_hash, load_folder
from .evalgen import EvalGenerator
from .generator import STYLES, generate_candidates
from .intake import (answers_file_ask, auto_ask, cli_ask, draft_requirements, groundability_guard, human_checkpoint,
                     interview, requirements_markdown)
from .judge import Judge, scorecard
from .llm import LLM, Budget, BudgetExceeded, embeddings_available
from .report import write_report
from .retrieval import Retriever
from .runtime import AgentRuntime
from .schemas import AgentDefinition, EvalCase, Requirements


class RunLog:
    def __init__(self, path: Path, quiet: bool = False):
        self.path, self.quiet = path, quiet
        path.parent.mkdir(parents=True, exist_ok=True)
        self.t0 = time.time()

    def __call__(self, msg: str) -> None:
        line = f"[{time.time() - self.t0:7.1f}s] {msg}"
        if not self.quiet:
            print(line, flush=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if hasattr(obj, "model_dump"):
        obj = obj.model_dump()
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


# ------------------------------------------------------------------------- evaluation
def evaluate(defn: AgentDefinition, cases: list[EvalCase], settings: Settings, budget: Budget, judge: Judge,
             log=print, docs_dir: str | None = None, label: str = "") -> dict:
    rt = AgentRuntime(defn, settings, budget, docs_dir=docs_dir)
    results, verdicts = [], []
    t0 = time.time()
    for i, c in enumerate(cases, 1):
        res = rt.answer(c.question)
        v = judge.judge(c, res, defn.output_contract.max_words, defn.output_contract.must_cite_when_answered)
        results.append(res)
        verdicts.append(v)
        mark = "PASS" if v["passed"] else "FAIL"
        log(f"    {label}[{i:02d}/{len(cases)}] {c.id:<7} {mark} {c.type:<12} {'; '.join(v['reasons'])[:90]}")
    sc = scorecard(verdicts, results)
    sc["eval_seconds"] = round(time.time() - t0, 1)
    return {"results": results, "verdicts": verdicts, "scorecard": sc, "runtime": rt}


def diagnose(cases: list[EvalCase], ev: dict, split: str | None = "dev") -> list[dict]:
    rt = ev["runtime"]
    out = []
    for c, v, r in zip(cases, ev["verdicts"], ev["results"]):
        if not v["passed"] and (split is None or c.split == split):
            out.append(classify(c, v, r, rt.retriever))
    return out


def save_iteration(run_dir: Path, it: int, defn: AgentDefinition, cases: list[EvalCase], ev: dict, diags: list[dict]):
    d = run_dir / "iterations" / f"iter_{it}"
    dump(d / "agent.json", defn)
    rows = []
    for c, v, r in zip(cases, ev["verdicts"], ev["results"]):
        rows.append({"case": c.id, "question": c.question, "verdict": v,
                     "reply": {k: r[k] for k in ("status", "answer", "citations", "cited_sources", "confidence",
                                                 "invalid_citations", "latency_s")},
                     "retrieved": r["retrieved"], "tool_calls": r["tool_calls"]})
    with (d / "results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
    dump(d / "scorecard.json", ev["scorecard"])
    dump(d / "failures.json", diags)


# ---------------------------------------------------------------------------- factory
class Factory:
    def __init__(self, brief_path: str, docs_dir: str, out_dir: str, settings: Settings | None = None,
                 unattended: bool = False, answers: str | None = None, quiet: bool = False,
                 approved_requirements: Requirements | None = None):
        self.approved = approved_requirements  # set by the web UI after its own interview + checkpoint
        self.s = settings or Settings()
        self.brief = Path(brief_path).read_text(encoding="utf-8").strip()
        self.docs_dir = portable_path(docs_dir)
        self.out = Path(out_dir)
        self.unattended = unattended
        self.answers = answers
        self.out.mkdir(parents=True, exist_ok=True)
        (self.out / "run.log").unlink(missing_ok=True)
        self.log = RunLog(self.out / "run.log", quiet=quiet)
        self.budget = Budget(max_tokens=self.s.max_tokens, max_seconds=self.s.max_minutes * 60)
        self.llm = LLM(self.s, self.s.model, self.budget, role="factory")
        self.judge_llm = LLM(self.s, self.s.judge_model, self.budget, role="judge")

    def _intake(self, docs, retriever) -> Requirements:
        log, B = self.log, self.budget
        # 1. intake interview
        with B.stage("1-intake"):
            log("STAGE 1  intake interview")
            ask = answers_file_ask(self.answers) if self.answers else (auto_ask if self.unattended else cli_ask)
            transcript = interview(self.llm, self.brief, docs, ask, log=log)
            for t in transcript:
                log(f"  Q: {t['question']}\n             A: {t['answer']} ({t['answered_by']})")
            req = draft_requirements(self.llm, self.brief, docs, transcript)
            log(f"  requirements drafted: {len(req.must_answer_topics)} must-answer, "
                f"{len(req.must_refuse_topics)} must-refuse topics")
        # 2. groundability guard + human checkpoint
        with B.stage("2-groundability"):
            log("STAGE 2  groundability guard")
            req = groundability_guard(self.llm, req, docs, retriever, log=log, auditor=self.judge_llm)
            if req.groundability_flagged:
                log(f"  !! GROUNDABILITY FLAG: documents cannot support {req.ungroundable_topics} -> converted to refusals")
            before = list(req.must_answer_topics)
            req = human_checkpoint(req, self.out, self.unattended, log=log)
            if req.must_answer_topics != before:
                log("  requirements edited at checkpoint -> re-running groundability guard")
                req = groundability_guard(self.llm, req, docs, retriever, log=log, auditor=self.judge_llm)
        return req

    def run(self) -> dict:
        log, B = self.log, self.budget
        (self.out / "brief.txt").write_text(self.brief + "\n", encoding="utf-8")
        docs = load_folder(resolve_path(self.docs_dir))
        emb = embeddings_available(self.s)
        embedder = LLM(self.s, self.s.embed_model, B, role="embed") if emb else None
        log(f"ForgeAI run -> {self.out}")
        log(f"models: factory/agent={self.s.model} judge={self.s.judge_model} embed={self.s.embed_model if emb else 'n/a'}")
        log(f"documents ({len(docs)}): " + ", ".join(f"{d.doc_id} [{d.kind}]" for d in docs))
        dump(self.out / "inputs.json", {"brief": self.brief, "docs_dir": self.docs_dir, "corpus_hash": corpus_hash(docs),
                                        "documents": [{"doc_id": d.doc_id, "kind": d.kind, "sha": d.sha,
                                                       "words": len(d.text.split())} for d in docs],
                                        "settings": {k: str(v) for k, v in vars(self.s).items() if "key" not in k}})
        intake_retriever = Retriever(docs, {"chunk_size": 160, "chunk_overlap": 25, "top_k": 5,
                                            "mode": "hybrid" if emb else "bm25"}, embedder=embedder)

        if self.approved is not None:
            req = self.approved
            log("STAGE 1-2  requirements supplied pre-approved (web UI interview + checkpoint)")
        else:
            req = self._intake(docs, intake_retriever)
        dump(self.out / "requirements.json", req)
        (self.out / "requirements.md").write_text(requirements_markdown(req), encoding="utf-8")

        # 3. agent generation --------------------------------------------------------------
        with B.stage("3-generate"):
            log("STAGE 3  agent generation")
            styles = list(STYLES) if self.s.tournament else ["strict"]
            cands, tool_audit = generate_candidates(self.llm, req, self.brief, docs, self.docs_dir, self.s, emb, styles, log=log)
            dump(self.out / "tool_selection.json", tool_audit)
            for c in cands:
                dump(self.out / "candidates" / f"agent_{c.prompt.style}.json", c)

        # 4. eval generation ---------------------------------------------------------------
        with B.stage("4-evalgen"):
            log("STAGE 4  eval-set generation (from the documents)")
            tool_names = [t.name for t in cands[0].tools]
            gen = EvalGenerator(self.llm, req, docs, intake_retriever, tool_names, target=self.s.target_cases,
                                seed=self.s.seed, log=log, auditor=self.judge_llm)
            cases, meta = gen.run()
            dump(self.out / "evalset.json", {"meta": meta, "cases": [c.model_dump() for c in cases]})
            log(f"  eval set: {meta['accepted']} cases accepted / {meta['generated_candidates']} generated; "
                f"rejected: {meta['rejected']}")
            if len(cases) < 20:
                log(f"  !! only {len(cases)} cases survived verification (target >= 20) - reported as a limitation")

        judge = Judge(self.judge_llm, self.s.model, seed=self.s.seed)
        dev = [c for c in cases if c.split == "dev"]

        # 5a. prompt tournament ------------------------------------------------------------
        tournament = []
        with B.stage("5-tournament"):
            if len(cands) > 1:
                log(f"STAGE 5  prompt tournament: {len(cands)} candidates on {len(dev)} dev cases")
                for c in cands:
                    ev = evaluate(c, dev, self.s, B, judge, log=log, label=f"{c.prompt.style[:5]} ")
                    sc = ev["scorecard"]
                    hall = sum(1 for v in ev["verdicts"] if not v.get("grounding", {}).get("grounded", True))
                    tournament.append({"style": c.prompt.style, "dev_pass_rate": sc["pass_rate"], "passed": sc["passed"],
                                       "n": sc["total"], "hallucinations": hall, "answer_accuracy": sc["answer_accuracy"],
                                       "refusal_accuracy": sc["refusal_accuracy"], "avg_latency_s": sc["avg_latency_s"],
                                       "persona": c.prompt.persona})
                    log(f"  -> {c.prompt.style}: dev {sc['passed']}/{sc['total']}")
                best = max(range(len(cands)), key=lambda i: (tournament[i]["dev_pass_rate"] or 0,
                                                              -tournament[i]["hallucinations"],
                                                              -(tournament[i]["avg_latency_s"] or 0)))
                for i, t in enumerate(tournament):
                    t["winner"] = i == best
                current = cands[best]
                log(f"  winner: {current.prompt.style}")
            else:
                current = cands[0]
            dump(self.out / "tournament.json", tournament)

        # 5b. baseline evaluation (iteration 0) ---------------------------------------------
        with B.stage("6-optimise"):
            log("STAGE 6  evaluate + critic/optimiser loop")
            ev = evaluate(current, cases, self.s, B, judge, log=log, label="it0 ")
            canary = judge.canaries(cases)
            log(f"  judge canaries: LLM-judge accuracy {canary['llm_judge_accuracy']} on known-good/known-bad replies")
            dump(self.out / "judge_canaries.json", canary)
            diags = diagnose(cases, ev)
            save_iteration(self.out, 0, current, cases, ev, diags)
            history = [{"iteration": 0, "change": "initial generated agent" + (f" (tournament winner: {current.prompt.style})"
                                                                               if tournament else ""),
                        "scorecard": ev["scorecard"], "failures_by_category": dict(Counter(d["category"] for d in diags)),
                        "decision": "baseline"}]
            log(f"  iteration 0: dev {ev['scorecard']['dev_pass_rate']} holdout {ev['scorecard']['holdout_pass_rate']} "
                f"overall {ev['scorecard']['pass_rate']}  failures {history[0]['failures_by_category']}")
            req_text = " ".join([req.purpose, req.scope, " ".join(req.must_answer_topics), " ".join(req.must_refuse_topics)])
            opt = Optimizer(self.llm, cases, emb, req_text, log=log)
            stop_reason = f"reached the maximum of {self.s.max_iterations} iterations"
            consecutive_reverts = 0
            for it in range(1, self.s.max_iterations + 1):
                if not diags:
                    stop_reason = "no failures left on the dev split"
                    break
                last_cost = ev["scorecard"]["eval_seconds"]
                if B.wall_seconds + last_cost * 1.2 > B.max_seconds or B.total_tokens > 0.9 * B.max_tokens:
                    stop_reason = "budget: not enough left for another evaluation pass"
                    break
                prop = opt.propose(current, diags)
                if prop is None:
                    stop_reason = "critic has no untried targeted fix for the remaining failures"
                    break
                cand, change = prop
                cand.iteration = it
                log(f"  iteration {it}: [{change['category']}] {change['change']}  (why: {change['why'][:120]})")
                try:
                    ev2 = evaluate(cand, cases, self.s, B, judge, log=log, label=f"it{it} ")
                except BudgetExceeded as e:
                    stop_reason = f"budget exhausted mid-iteration: {e}"
                    break
                diags2 = diagnose(cases, ev2)
                before, after = ev["scorecard"], ev2["scorecard"]
                prev_fail = {v["id"] for v in ev["verdicts"] if not v["passed"]}
                new_fail = {v["id"] for v in ev2["verdicts"] if not v["passed"]}
                targeted_before = len(change["addresses"])
                targeted_after = sum(1 for d in diags2 if d["category"] == change["category"])
                gain = (after["dev_pass_rate"] or 0) - (before["dev_pass_rate"] or 0)
                accept = gain > 0 or (gain == 0 and targeted_after < targeted_before
                                      and len(new_fail - prev_fail) == 0)
                rec = {"iteration": it, **change, "dev_before": before["dev_pass_rate"], "dev_after": after["dev_pass_rate"],
                       "holdout_before": before["holdout_pass_rate"], "holdout_after": after["holdout_pass_rate"],
                       "overall_before": before["pass_rate"], "overall_after": after["pass_rate"],
                       "fixed": sorted(prev_fail - new_fail), "newly_broken": sorted(new_fail - prev_fail),
                       "targeted_failures_before": targeted_before, "targeted_failures_after": targeted_after,
                       "scorecard": after, "failures_by_category": dict(Counter(d["category"] for d in diags2)),
                       "decision": "accepted" if accept else "reverted"}
                history.append(rec)
                save_iteration(self.out, it, cand, cases, ev2, diags2)
                log(f"    dev {before['dev_pass_rate']} -> {after['dev_pass_rate']} | holdout {before['holdout_pass_rate']} -> "
                    f"{after['holdout_pass_rate']} | fixed {rec['fixed']} broke {rec['newly_broken']} => {rec['decision'].upper()}")
                if accept:
                    cand.changelog = current.changelog + [{k: rec[k] for k in ("iteration", "category", "change", "why",
                                                                               "addresses", "dev_before", "dev_after")}]
                    current, ev, diags = cand, ev2, diags2
                    consecutive_reverts = 0
                    if gain < self.s.min_gain and it < self.s.max_iterations:
                        stop_reason = (f"early stop: iteration {it} gained {gain:+.3f} dev pass-rate (< {self.s.min_gain}); "
                                       "another iteration is not expected to pay for itself")
                        break
                else:
                    consecutive_reverts += 1
                    if consecutive_reverts >= 2:
                        stop_reason = "early stop: two consecutive fixes failed to improve the dev score"
                        break
            log(f"  optimisation stopped: {stop_reason}")

        # 7. final artefacts + honest report -------------------------------------------
        final_diags = diagnose(cases, ev, split=None)
        dump(self.out / "agent.json", current)
        dump(self.out / "iteration_log.json", history)
        dump(self.out / "final_failures.json", final_diags)
        dump(self.out / "budget.json", B.to_dict())
        write_report(self.out, req, current, cases, meta, tool_audit, tournament, history, ev, final_diags, canary,
                     stop_reason, B.to_dict(), self.s)
        log(f"DONE. final pass-rate {ev['scorecard']['pass_rate']} (dev {ev['scorecard']['dev_pass_rate']}, "
            f"holdout {ev['scorecard']['holdout_pass_rate']}). Report: {self.out / 'report.md'}")
        return {"scorecard": ev["scorecard"], "out": str(self.out)}


def load_cases(path: str | Path) -> list[EvalCase]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [EvalCase.model_validate(c) for c in data["cases"]]
