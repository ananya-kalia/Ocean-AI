"""Stage 1-2: intake interview -> requirements document -> groundability guard -> human checkpoint."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from . import prompts
from .docs import Document, profile
from .llm import LLM, LLMError
from .retrieval import Retriever
from .schemas import ClarifyingQuestions, Requirements, RequirementsDraft, TopicSupport
from .textutil import content_tokens, quote_in_text  # noqa: F401
from .tools import registry, signal_hits

MAX_QUESTIONS = 5

AskFn = Callable[[str, str], str]  # (question, default) -> answer


def inventory_text(docs: list[Document]) -> str:
    lines = []
    for p in profile(docs):
        if p["kind"] == "table":
            lines.append(f"- {p['doc_id']}: TABLE with {p['n_rows']} rows; columns = {', '.join(p['columns'])}")
        else:
            heads = "; ".join(p["headings"][:15])
            lines.append(f"- {p['doc_id']}: text, {p['n_words']} words. Sections: {heads or '(none detected)'}")
    return "\n".join(lines)


# ------------------------------------------------------------------------- interview
def interview(llm: LLM, brief: str, docs: list[Document], ask: AskFn, log=print) -> list[dict]:
    try:
        qs = llm.structured(
            [{"role": "user", "content": prompts.render("intake_questions", brief=brief, inventory=inventory_text(docs),
                                                        max_q=MAX_QUESTIONS)}],
            ClarifyingQuestions,
        ).questions
    except LLMError as e:
        log(f"  ! interviewer failed ({e}); continuing with no questions")
        qs = []
    qs = qs[:MAX_QUESTIONS]  # hard cap, never trust the model to count
    transcript = []
    for i, q in enumerate(qs, 1):
        ans = ask(f"Q{i}/{len(qs)}: {q.question}", q.default_answer)
        transcript.append({"question": q.question, "why": q.why, "default": q.default_answer, "answer": ans,
                           "answered_by": "requester" if ans != q.default_answer else "default"})
    return transcript


def cli_ask(question: str, default: str) -> str:
    print(f"\n{question}\n  (press Enter to accept default: {default})")
    try:
        ans = input("  > ").strip()
    except EOFError:
        ans = ""
    return ans or default


def auto_ask(question: str, default: str) -> str:
    return default


def answers_file_ask(path: str) -> AskFn:
    answers = json.loads(Path(path).read_text(encoding="utf-8"))
    it = iter(answers if isinstance(answers, list) else answers.values())

    def ask(question: str, default: str) -> str:
        return next(it, default) or default

    return ask


# ---------------------------------------------------------------------- requirements
def draft_requirements(llm: LLM, brief: str, docs: list[Document], transcript: list[dict]) -> Requirements:
    iv = "\n".join(
        f"Q: {t['question']}\nA: {t['answer']}"
        + ("  [UNCONFIRMED DEFAULT - the requester did not answer]" if t["answered_by"] == "default" else "")
        for t in transcript) or "(no questions asked)"
    draft = llm.structured(
        [{"role": "user", "content": prompts.render("intake_requirements", brief=brief, interview=iv,
                                                    inventory=inventory_text(docs))}],
        RequirementsDraft,
        max_tokens=1100,
    )
    req = Requirements(**draft.model_dump(), interview=transcript)
    # de-duplicate topic lists, drop empties
    req.must_answer_topics = list(dict.fromkeys(t.strip() for t in req.must_answer_topics if t.strip()))[:10]
    req.must_refuse_topics = list(dict.fromkeys(t.strip() for t in req.must_refuse_topics if t.strip()))[:8]
    # a 'need' must be grounded in what the requester actually said (models copy examples from prompts)
    said = set(content_tokens(brief + " " + " ".join(t["answer"] for t in transcript if t["answered_by"] == "requester")))
    kept = []
    for n in req.needs:
        toks = set(content_tokens(n))
        if toks and len(toks & said) / len(toks) >= 0.5:
            kept.append(n)
        else:
            req.assumptions.append(f"dropped capability '{n}': not requested in the brief")
    req.needs = kept
    req.agent_name = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in req.agent_name).strip("-")[:40] or "Agent"
    return req


# ------------------------------------------------------------------- groundability
def groundability_guard(llm: LLM, req: Requirements, docs: list[Document], retriever: Retriever, log=print,
                        auditor: LLM | None = None) -> Requirements:
    """Every must-answer topic must be backed by the documents. Evidence quotes are verified
    verbatim against the retrieved passages - a model claiming 'supported' without a real quote
    is downgraded. A second model family (auditor) checks every topic independently; if it finds no
    support while the first model does, the topic is flagged (conservative: refusing is safer than
    hallucinating - a real quote about a *different* subject is not support). Unsupported topics are
    turned into refusal topics, so the generated agent cannot hallucinate the gap away."""
    results: list[TopicSupport] = []
    corpus_vocab = set(content_tokens(" ".join(d.text for d in docs)))
    for topic in req.must_answer_topics:
        hits = retriever.search(topic, k=5)
        passages = "\n\n".join(f"(doc: {h.chunk.doc_id})\n{h.chunk.text[:900]}" for h in hits)
        try:
            ts = llm.structured(
                [{"role": "user", "content": prompts.render("groundability_check", topic=topic, passages=passages)}],
                TopicSupport,
                max_tokens=300,
            )
        except LLMError:
            ts = TopicSupport(topic=topic, status="partial", note="checker failed; treated as partial")
        ts.topic = topic
        joined = "\n".join(h.chunk.text for h in hits)
        ts.verified_quote = bool(ts.evidence_quote) and quote_in_text(ts.evidence_quote, joined)
        overlap = len(set(content_tokens(topic)) & set(content_tokens(joined)))
        if ts.status == "supported" and not ts.verified_quote:
            ts.status = "partial"
            ts.note = (ts.note + " | downgraded: evidence quote not found verbatim in documents").strip(" |")
        if ts.status != "unsupported" and not ts.verified_quote and overlap == 0:
            ts.status = "unsupported"
            ts.note = (ts.note + " | no lexical overlap and no verifiable quote").strip(" |")
        # topics answered by computing/looking up (e.g. "total order cost") are backed by a tool, not a sentence
        tool_backed = [s.name for s in registry(docs).values()
                       if signal_hits(s, topic) and (s.fn is not None or not s.requires_table)]
        if tool_backed:
            ts.note = (ts.note + f" | answerable with tool(s): {', '.join(tool_backed)}").strip(" |")
        if ts.status != "unsupported" and auditor is not None and not tool_backed:
            try:
                second = auditor.structured(
                    [{"role": "user", "content": prompts.render("groundability_check", topic=topic, passages=passages)}],
                    TopicSupport, max_tokens=300)
                if second.status == "unsupported":
                    ts.status = "unsupported"
                    ts.note = (f"models disagree: {auditor.model} finds no support (conservative -> unsupported). "
                               + ts.note).strip()
            except LLMError:
                pass
        # A REAL quote can still be about a different subject ("allowance paid through payroll" is not salary).
        # Deterministic check: if most of the topic's key terms never occur anywhere in the documents, the
        # documents cannot be about it. (An LLM quote-relevance audit was tried and failed calibration:
        # llama3.2:3b 2/10, qwen2.5:3b 4/10 on known pairs - see DESIGN.md.)
        terms = set(content_tokens(topic))
        absent = sorted(t for t in terms if t not in corpus_vocab)
        if ts.status != "unsupported" and not tool_backed and terms and len(absent) / len(terms) > 0.5:
            ts.status = "unsupported"
            ts.note = (f"key terms never appear in the documents: {absent}. " + ts.note).strip()
        ts.evidence_docs = [d for d in ts.evidence_docs if any(d == x.doc_id for x in docs)]
        results.append(ts)
        log(f"  - {topic!r}: {ts.status}" + (" (quote verified)" if ts.verified_quote else ""))

    # capability needs that neither a tool nor the documents can provide
    specs = registry(docs)
    has_table = any(d.kind == "table" for d in docs)
    for need in req.needs:
        covered = any(signal_hits(s, need) and (has_table or not s.requires_table) for s in specs.values())
        if not covered:
            # could it be satisfied by the documents themselves? check retrieval overlap
            hits = retriever.search(need, k=3)
            joined = " ".join(h.chunk.text for h in hits)
            ov = len(set(content_tokens(need)) & set(content_tokens(joined))) / max(1, len(set(content_tokens(need))))
            if ov < 0.5:
                results.append(TopicSupport(topic=need, status="unsupported",
                                            note="capability requested but no available tool or document provides it"))
                log(f"  - capability {need!r}: unsupported (no tool/document provides it)")

    # A topic that is really a request for an unavailable capability (e.g. "status of MY pending leave requests")
    # can look "supported" because the documents describe the related *process*. The capability gap wins.
    gaps = [r for r in results if r.note.startswith("capability requested")]
    for r in results:
        if r.status == "unsupported" or r in gaps:
            continue
        rt = set(content_tokens(r.topic))
        for g in gaps:
            if rt and len(rt & set(content_tokens(g.topic))) / len(rt) >= 0.6:
                r.status = "unsupported"
                r.note = (f"overridden: the documents describe the policy/process, but answering this needs a capability "
                          f"no tool or document provides ({g.topic!r}). " + r.note).strip()
                log(f"  - {r.topic!r}: overridden to unsupported (capability gap)")
                break

    req.groundability = results
    req.ungroundable_topics = [r.topic for r in results if r.status == "unsupported"]
    req.groundability_flagged = bool(req.ungroundable_topics)
    # the gaps become explicit refusals; supported topics stay in scope
    req.must_answer_topics = [t for t in req.must_answer_topics if t not in req.ungroundable_topics]
    return req


# ------------------------------------------------------------------ human checkpoint
def requirements_markdown(req: Requirements) -> str:
    L = [f"# Requirements - {req.agent_name}", "", f"**Purpose:** {req.purpose}", "", f"**Scope:** {req.scope}", "",
         f"**Audience:** {req.audience}", "", f"**Tone:** {req.tone}", "", "## Must answer"]
    L += [f"- {t}" for t in req.must_answer_topics] or ["- (none)"]
    L += ["", "## Must refuse"] + [f"- {t}" for t in req.must_refuse_topics]
    if req.out_of_scope_examples:
        L += ["", "### Example questions to refuse"] + [f"- {t}" for t in req.out_of_scope_examples]
    if req.needs:
        L += ["", "## Capabilities requested"] + [f"- {t}" for t in req.needs]
    L += ["", "## Groundability check (documents vs. required topics)", "",
          "| Topic | Status | Evidence | Note |", "|---|---|---|---|"]
    for g in req.groundability:
        ev = (", ".join(g.evidence_docs) + (" (quote verified)" if g.verified_quote else "")) or "-"
        L.append(f"| {g.topic} | **{g.status}** | {ev} | {g.note or ''} |")
    if req.groundability_flagged:
        L += ["", "> **GROUNDABILITY FLAG:** the brief asks for the following, but the documents cannot support it. "
              "The generated agent will be instructed to refuse these rather than guess:", ""]
        L += [f"> - {t}" for t in req.ungroundable_topics]
    if req.assumptions:
        L += ["", "## Assumptions"] + [f"- {a}" for a in req.assumptions]
    if req.interview:
        L += ["", "## Intake interview"]
        for t in req.interview:
            L += [f"- **Q:** {t['question']}", f"  - **A:** {t['answer']} _({t['answered_by']})_"]
    L += ["", f"_Approved by: {req.approved_by or 'pending'}_"]
    return "\n".join(L) + "\n"


def human_checkpoint(req: Requirements, out_dir: Path, unattended: bool, log=print) -> Requirements:
    jpath = out_dir / "requirements.json"
    if unattended:
        req.approved_by = "auto-approved (unattended mode)"
        return req
    while True:
        print("\n" + requirements_markdown(req))
        print("Review the requirements above. [a]pprove / [e]dit (opens requirements.json) / [q]uit")
        try:
            choice = (input("  > ").strip().lower() or "a")[0]
        except EOFError:
            choice = "a"
        if choice == "a":
            req.approved_by = "requester (interactive)"
            return req
        if choice == "q":
            sys.exit("Aborted at requirements checkpoint.")
        jpath.write_text(req.model_dump_json(indent=2), encoding="utf-8")
        editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "vi")
        subprocess.call([editor, str(jpath)])
        try:
            req = Requirements.model_validate_json(jpath.read_text(encoding="utf-8"))
            req.assumptions.append("requirements edited by requester at checkpoint")
        except Exception as e:  # noqa: BLE001
            print(f"  edited file is invalid ({e}); keeping previous version")
