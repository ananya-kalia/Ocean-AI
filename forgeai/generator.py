"""Stage 3: requirements + documents -> declarative agent definition(s)."""
from __future__ import annotations

import datetime as dt
import json
import re
import statistics

from pydantic import BaseModel

from . import prompts
from .config import Settings
from .docs import Document, _split_paragraphs, corpus_hash
from .llm import LLM, LLMError
from .schemas import (AgentDefinition, ModelConfig, OutputContract, PromptSpec, Requirements, RetrievalConfig,
                      ToolChoice)
from .textutil import content_tokens, normalize, quote_in_text
from .tools import registry, signal_hits

STYLES = {
    "strict": "precise and rule-oriented; a compliance-minded expert who is brief and exact.",
    "conversational": "warm, plain-spoken and helpful, like an experienced colleague explaining things clearly.",
    "stepwise": "methodical; an analyst who checks the sources carefully before answering.",
}


class _Persona(BaseModel):
    persona: str


class _ToolPick(BaseModel):
    name: str
    reason: str = ""
    evidence: str = ""


class _ToolPicks(BaseModel):
    tools: list[_ToolPick] = []


# --------------------------------------------------------------------------- retrieval
def choose_retrieval(docs: list[Document], embeddings: bool) -> RetrievalConfig:
    text_docs = [d for d in docs if d.kind == "text"]
    tables = [d for d in docs if d.kind == "table"]
    para_lens = []
    for d in text_docs:  # heading/clause-aware paragraphs (PDF text has no reliable blank lines)
        para_lens += [len(p.split()) for _, p in _split_paragraphs(d)]
    med_para = statistics.median(para_lens) if para_lens else 60
    total_words = sum(len(d.text.split()) for d in text_docs)
    # dense, clause-style policies -> smaller chunks keep one rule per chunk; long prose -> bigger chunks
    chunk = 140 if med_para < 45 else 180 if med_para < 90 else 240
    top_k = 5 if len(docs) <= 3 else 6
    if tables:
        top_k += 1  # table rows are small chunks; give them room alongside prose
    why = [f"median paragraph {med_para:.0f} words -> chunk_size {chunk}",
           f"{len(docs)} documents ({len(tables)} tables, {total_words} words of prose) -> top_k {top_k}",
           "hybrid BM25+dense retrieval (exact terms such as part numbers AND paraphrases)" if embeddings
           else "BM25 only (embedding model unavailable)"]
    return RetrievalConfig(chunk_size=chunk, chunk_overlap=max(20, chunk // 6), top_k=top_k,
                           mode="hybrid" if embeddings else "bm25", query_expansion=False, rationale="; ".join(why))


# ------------------------------------------------------------------------------- tools
def choose_tools(llm: LLM, req: Requirements, brief: str, docs: list[Document], log=print) -> tuple[list[ToolChoice], list[dict]]:
    """LLM proposes; deterministic checks dispose. Returns (tools, audit trail)."""
    specs = registry(docs)
    has_table = any(d.kind == "table" for d in docs)
    doc_kinds = ", ".join(f"{d.doc_id} ({d.kind})" for d in docs)
    cards = "\n".join(f"- {s.name}: {s.description} Needed when: {s.when_needed}" for s in specs.values())
    try:
        picks = llm.structured(
            [{"role": "user", "content": prompts.render(
                "generator_tools", purpose=req.purpose, scope=req.scope, topics="; ".join(req.must_answer_topics),
                needs="; ".join(req.needs) or "(none)", brief=brief, doc_kinds=doc_kinds, tools=cards)}],
            _ToolPicks,
        ).tools
    except LLMError:
        picks = []

    # Only the requester's OWN words can justify a tool: the brief + interview answers they actually typed.
    # Model-written 'needs' and unattended default answers are excluded (a 3B model copies prompt examples into them).
    stated = " ".join([brief] + [t["answer"] for t in req.interview if t.get("answered_by") == "requester"])
    # ...and not the parts of the brief the groundability guard already ruled out (e.g. "how much salary")
    for gap in req.ungroundable_topics:
        for sent in re.split(r"(?<=[.!?])\s+", stated):
            if len(set(content_tokens(gap)) & set(content_tokens(sent))) >= max(1, len(content_tokens(gap)) // 2):
                stated = stated.replace(sent, " ")
    audit, chosen = [], {}
    for p in picks:
        spec = specs.get(p.name)
        row = {"tool": p.name, "proposed_by": "llm", "reason": p.reason, "evidence": p.evidence}
        if spec is None:
            row["verdict"] = "rejected: not in registry"
        elif spec.requires_table and not has_table:
            row["verdict"] = "rejected: needs a table document and the folder has none"
        elif not signal_hits(spec, stated):
            row["verdict"] = "rejected: nothing the requester said calls for it"
        else:
            row["verdict"] = "accepted"
            row["signals"] = signal_hits(spec, stated)
            row["evidence_verified"] = bool(p.evidence) and quote_in_text(p.evidence, stated + " " + req.model_dump_json())
            chosen[p.name] = ToolChoice(name=p.name, reason=p.reason, evidence=p.evidence, decided_by="llm+rule-check")
        audit.append(row)

    # tools the model missed but the requester's words clearly call for (>= 2 distinct signals, so one
    # incidental word is not enough)
    for name, spec in specs.items():
        if name in chosen or (spec.requires_table and not has_table):
            continue
        hits = signal_hits(spec, stated)
        if len(hits) >= 2:
            chosen[name] = ToolChoice(name=name, reason=f"requester's words call for it: {', '.join(hits)}",
                                      evidence=hits[0], decided_by="rule")
            audit.append({"tool": name, "proposed_by": "rule", "verdict": "added: requester's words", "signals": hits})
    for row in audit:
        log(f"  - tool {row['tool']}: {row['verdict']}")
    if not audit:
        log("  - no tools needed")
    return list(chosen.values()), audit


# -------------------------------------------------------------------------- prompts
def write_persona(llm: LLM, req: Requirements, style: str) -> str:
    try:
        out = llm.structured(
            [{"role": "user", "content": prompts.render(
                "generator_persona", style_desc=STYLES[style], agent_name=req.agent_name, purpose=req.purpose,
                audience=req.audience, tone=req.tone, scope=req.scope)}],
            _Persona,
            max_tokens=350,
        )
        persona = out.persona.strip()
    except LLMError:
        persona = ""
    if len(persona.split()) < 12:  # fallback: deterministic template, never ship an empty persona
        persona = (f"You are {req.agent_name}, an assistant for {req.audience}. {req.purpose} "
                   f"Tone: {req.tone} You answer only from the company documents supplied with each question.")
    return persona


def refusal_message(req: Requirements) -> str:
    topics = ", ".join(req.must_answer_topics[:3])
    return (f"Sorry, I can't answer that from the documents I have. I can help with questions about {topics}."
            if topics else "Sorry, I can't answer that from the documents I have.")


def build_definition(req: Requirements, docs: list[Document], docs_dir: str, settings: Settings, persona: str,
                     style: str, retrieval: RetrievalConfig, tools: list[ToolChoice]) -> AgentDefinition:
    concise = any(w in normalize(req.tone) for w in ("concise", "brief", "short", "succinct", "to the point"))
    return AgentDefinition(
        name=req.agent_name,
        description=req.purpose,
        created=dt.datetime.now().isoformat(timespec="seconds"),
        docs_dir=docs_dir,
        corpus_hash=corpus_hash(docs),
        model=ModelConfig(name=settings.model, temperature=0.1, max_tokens=450),
        prompt=PromptSpec(style=style, persona=persona, must_answer=req.must_answer_topics,
                          must_refuse=req.must_refuse_topics, ungroundable=req.ungroundable_topics, rules=[],
                          refusal_message=refusal_message(req)),
        retrieval=retrieval,
        tools=tools,
        output_contract=OutputContract(max_words=120 if concise else 170),
        max_tool_steps=2 if tools else 0,
    )


def generate_candidates(llm: LLM, req: Requirements, brief: str, docs: list[Document], docs_dir: str,
                        settings: Settings, embeddings: bool, styles: list[str], log=print):
    retrieval = choose_retrieval(docs, embeddings)
    log(f"  retrieval: {retrieval.rationale}")
    tools, audit = choose_tools(llm, req, brief, docs, log=log)
    cands = []
    for st in styles:
        persona = write_persona(llm, req, st)
        cands.append(build_definition(req, docs, docs_dir, settings, persona, st, retrieval, tools))
    return cands, audit


def definition_json(defn: AgentDefinition) -> str:
    return json.dumps(defn.model_dump(), indent=2, ensure_ascii=False)
