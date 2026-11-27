"""Stretch goals: regression mode (documents changed -> re-run the old eval set against the regenerated
agent) and factory-vs-human baseline comparison."""
from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

from .config import Settings, portable_path, resolve_path
from .docs import corpus_hash, load_folder
from .generator import choose_retrieval, choose_tools
from .intake import groundability_guard, requirements_markdown
from .judge import Judge
from .llm import LLM, Budget, embeddings_available
from .pipeline import RunLog, dump, evaluate, load_cases
from .report import pct, wilson
from .retrieval import Retriever
from .schemas import AgentDefinition, Requirements
from .textutil import quote_in_text


def _final_verdicts(run_dir: Path) -> dict[str, dict]:
    its = sorted((run_dir / "iterations").glob("iter_*"), key=lambda p: int(p.name.split("_")[1]))
    hist = json.loads((run_dir / "iteration_log.json").read_text(encoding="utf-8"))
    accepted = [h["iteration"] for h in hist if h["decision"] in ("baseline", "accepted")]
    d = run_dir / "iterations" / f"iter_{accepted[-1]}" if accepted else its[-1]
    out = {}
    for line in (d / "results.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        out[row["case"]] = row["verdict"]
    return out


def regress(run_dir: str, new_docs: str, out_dir: str, settings: Settings | None = None) -> dict:
    s = settings or Settings()
    run, out = Path(run_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").unlink(missing_ok=True)
    log = RunLog(out / "run.log")
    B = Budget(max_tokens=s.max_tokens, max_seconds=s.max_minutes * 60)
    llm = LLM(s, s.model, B)
    old_def = AgentDefinition.model_validate_json((run / "agent.json").read_text(encoding="utf-8"))
    req = Requirements.model_validate_json((run / "requirements.json").read_text(encoding="utf-8"))
    brief = (run / "brief.txt").read_text(encoding="utf-8")
    cases = load_cases(run / "evalset.json")
    old_docs = load_folder(resolve_path(old_def.docs_dir))
    docs = load_folder(resolve_path(new_docs))
    emb = embeddings_available(s)
    embedder = LLM(s, s.embed_model, B, role="embed") if emb else None
    log(f"REGRESSION: {run} with documents {new_docs}")

    # document diff
    old_map, new_map = {d.doc_id: d for d in old_docs}, {d.doc_id: d for d in docs}
    doc_diff = {"added": sorted(set(new_map) - set(old_map)), "removed": sorted(set(old_map) - set(new_map)),
                "changed": sorted(k for k in set(old_map) & set(new_map) if old_map[k].sha != new_map[k].sha),
                "unchanged": sorted(k for k in set(old_map) & set(new_map) if old_map[k].sha == new_map[k].sha)}
    log(f"  document diff: {doc_diff}")

    # regenerate: re-check groundability on the new corpus, re-select retrieval + tools, keep learned prompt rules
    req2 = Requirements.model_validate(copy.deepcopy(req.model_dump()))
    req2.must_answer_topics = list(dict.fromkeys(req.must_answer_topics + [t for t in req.ungroundable_topics
                                                                           if t not in req.needs]))
    req2.must_refuse_topics = list(req.must_refuse_topics)
    r = Retriever(docs, {"chunk_size": 160, "chunk_overlap": 25, "top_k": 5, "mode": "hybrid" if emb else "bm25"},
                  embedder=embedder)
    log("  re-running groundability guard on the new documents")
    req2 = groundability_guard(llm, req2, docs, r, log=log, auditor=LLM(s, s.judge_model, B, role="judge"))
    (out / "requirements.md").write_text(requirements_markdown(req2), encoding="utf-8")
    new_def = copy.deepcopy(old_def)
    new_def.docs_dir = portable_path(new_docs)
    new_def.corpus_hash = corpus_hash(docs)
    new_def.prompt.must_answer = req2.must_answer_topics
    new_def.prompt.ungroundable = req2.ungroundable_topics
    fresh = choose_retrieval(docs, emb)
    # keep the optimiser's tuning where it moved away from defaults
    new_def.retrieval.rationale = fresh.rationale + " | optimiser-tuned values carried over from the previous agent"
    tools, audit = choose_tools(llm, req2, brief, docs, log=log)
    new_def.tools = tools
    dump(out / "agent.json", new_def)

    judge = Judge(LLM(s, s.judge_model, B, role="judge"), s.model)
    ev = evaluate(new_def, cases, s, B, judge, log=log, label="regr ")
    old_v = _final_verdicts(run)
    corpus_new = "\n".join(d.text for d in docs)
    rows, counts = [], Counter()
    for c, v in zip(cases, ev["verdicts"]):
        was, now = old_v.get(c.id, {}).get("passed"), v["passed"]
        stale = bool(c.evidence_quotes) and not all(quote_in_text(q, corpus_new) for q in c.evidence_quotes)
        src_changed = [s_ for s_ in c.expected_sources if s_ in doc_diff["changed"] + doc_diff["removed"]]
        if was and not now:
            kind = "STALE TEST - evidence no longer in documents (expected break)" if stale else "REGRESSION"
        elif not was and now:
            kind = "now passing"
        elif was and now:
            kind = "stale test still passing - check: agent may answer from old facts" if stale else "still passing"
        else:
            kind = "still failing"
        counts[kind] += 1
        rows.append({"case": c.id, "type": c.type, "was": was, "now": now, "kind": kind, "stale": stale,
                     "source_changed": src_changed, "question": c.question, "reasons": v["reasons"],
                     "answer": ev["results"][cases.index(c)]["answer"][:200]})
    dump(out / "regression.json", {"doc_diff": doc_diff, "counts": counts, "cases": rows, "scorecard": ev["scorecard"]})
    old_sc = json.loads((run / "iteration_log.json").read_text(encoding="utf-8"))
    old_rate = [h for h in old_sc if h["decision"] in ("baseline", "accepted")][-1]["scorecard"]["pass_rate"]
    L = [f"# Regression report - {old_def.name}", "",
         f"Old run: `{run}`; new documents: `{new_docs}`.", "",
         "## Document changes", ""] + [f"- **{k}**: {', '.join(v) or '-'}" for k, v in doc_diff.items()] + [
        "", "## Result", "",
        f"Old eval set ({len(cases)} cases) on the regenerated agent: **{pct(ev['scorecard']['pass_rate'])}** "
        f"(was {pct(old_rate)}; 95% CI now {wilson(ev['scorecard']['pass_rate'], len(cases))}).", "",
        "| outcome | cases |", "|---|---|"] + [f"| {k} | {n} |" for k, n in counts.most_common()] + [
        "", "A **stale test** is a case whose evidence sentence no longer exists in the new documents. Its expected answer "
        "is out of date, so a failure there is the agent correctly following the new documents, not a regression. "
        "A **regression** is a case whose evidence is unchanged but which no longer passes.", "",
        "## Groundability on the new documents", "",
        f"Ungroundable now: {', '.join(req2.ungroundable_topics) or 'none'} (before: {', '.join(req.ungroundable_topics) or 'none'})", "",
        "## Case-level changes", "", "| case | type | was | now | outcome | source changed | notes |", "|---|---|---|---|---|---|---|"]
    for r_ in rows:
        if r_["kind"] not in ("still passing",):
            L.append(f"| {r_['case']} | {r_['type']} | {r_['was']} | {r_['now']} | {r_['kind']} | "
                     f"{', '.join(r_['source_changed']) or '-'} | {'; '.join(r_['reasons'])[:80]} |")
    (out / "regression_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"DONE. {dict(counts)} -> {out / 'regression_report.md'}")
    return {"counts": dict(counts), "scorecard": ev["scorecard"]}


def compare(run_dir: str, other_agent: str, out_path: str, settings: Settings | None = None, label: str = "human") -> dict:
    """Run the run's eval set against another agent definition (e.g. a hand-written one) and compare per case."""
    s = settings or Settings()
    run = Path(run_dir)
    B = Budget(max_tokens=s.max_tokens, max_seconds=s.max_minutes * 60)
    cases = load_cases(run / "evalset.json")
    other = AgentDefinition.model_validate_json(Path(other_agent).read_text(encoding="utf-8"))
    log = RunLog(Path(out_path).with_suffix(".log"))
    judge = Judge(LLM(s, s.judge_model, B, role="judge"), s.model)
    ev = evaluate(other, cases, s, B, judge, log=log, label=f"{label} ")
    factory = _final_verdicts(run)
    fac_def = AgentDefinition.model_validate_json((run / "agent.json").read_text(encoding="utf-8"))
    rows = []
    for c, v in zip(cases, ev["verdicts"]):
        f = factory.get(c.id, {}).get("passed")
        rows.append((c, f, v["passed"], v["reasons"]))
    f_rate = sum(1 for _, f, _, _ in rows if f) / len(rows)
    h_rate = ev["scorecard"]["pass_rate"]
    by_type: dict[str, list] = {}
    for c, f, h, _ in rows:
        by_type.setdefault(c.type, []).append((f, h))
    L = [f"# Factory vs {label} baseline - {fac_def.name}", "",
         f"Same eval set ({len(cases)} cases, generated by the factory), same judge, same model (`{s.model}`).", "",
         "| | factory agent | " + label + " agent |", "|---|---|---|",
         f"| overall pass rate | **{pct(f_rate)}** | **{pct(h_rate)}** |"]
    for t, pairs in sorted(by_type.items()):
        L.append(f"| {t} (n={len(pairs)}) | {pct(sum(bool(a) for a, _ in pairs) / len(pairs))} | "
                 f"{pct(sum(bool(b) for _, b in pairs) / len(pairs))} |")
    L += [f"| retrieval | {fac_def.retrieval.mode}, chunk {fac_def.retrieval.chunk_size}, k={fac_def.retrieval.top_k} | "
          f"{other.retrieval.mode}, chunk {other.retrieval.chunk_size}, k={other.retrieval.top_k} |",
          f"| prompt rules | {len(fac_def.prompt.rules)} optimiser rules, style {fac_def.prompt.style} | "
          f"{len(other.prompt.rules)} hand-written rules, style {other.prompt.style} |",
          f"| tools | {', '.join(t.name for t in fac_def.tools) or 'none'} | {', '.join(t.name for t in other.tools) or 'none'} |",
          "", "## Where the factory wins", ""]
    wins = [(c, r) for c, f, h, r in rows if f and not h]
    loses = [(c, r) for c, f, h, r in rows if h and not f]
    L += [f"- **{c.id}** ({c.type}): {c.question} - {label} agent: {'; '.join(r)}" for c, r in wins] or ["- none"]
    L += ["", f"## Where the {label} agent wins", ""]
    L += [f"- **{c.id}** ({c.type}): {c.question}" for c, _ in loses] or ["- none"]
    L += ["", f"Both pass: {sum(1 for _, f, h, _ in rows if f and h)}; both fail: {sum(1 for _, f, h, _ in rows if not f and not h)}."]
    Path(out_path).write_text("\n".join(L) + "\n", encoding="utf-8")
    dump(Path(out_path).with_suffix(".json"), {"factory_pass_rate": f_rate, "other_pass_rate": h_rate,
                                               "scorecard": ev["scorecard"], "verdicts": ev["verdicts"]})
    return {"factory": f_rate, label: h_rate}
