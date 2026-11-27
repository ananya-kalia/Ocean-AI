"""Generic agent runtime: loads ANY ForgeAI agent definition and answers questions with it.

Pipeline per question: retrieve -> (optional) plan + execute tool calls (<= max_tool_steps rounds)
-> answer under the output contract -> post-guards (citation validation, contract repair)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

from .config import Settings, resolve_path
from .docs import load_folder
from .llm import LLM, Budget, LLMError, embeddings_available
from .retrieval import Retriever
from .schemas import AgentDefinition, AgentReply, PromptSpec, ToolPlan
from .tools import registry, run_tool


# ------------------------------------------------------------------- prompt rendering
def render_system_prompt(defn: AgentDefinition) -> str:
    p: PromptSpec = defn.prompt
    c = defn.output_contract
    tool_names = [t.name for t in defn.tools]
    scope = "\n".join(f"- {t}" for t in p.must_answer) or "- the topics covered by the provided documents"
    refuse = list(p.must_refuse)
    refuse += [f"{t} (the documents do not contain this information)" for t in p.ungroundable]
    refuse_txt = "\n".join(f"- {t}" for t in refuse) or "- anything not covered by the documents"
    tools_txt = (
        f"You may use these tools: {', '.join(tool_names)}. Tool results are listed as [T#] and count as evidence."
        if tool_names
        else "You have no tools. Use only the CONTEXT passages."
    )
    contract = (
        'Reply with ONLY a JSON object: {"status": "answered" | "refused" | "clarify", "answer": string, '
        '"citations": [labels like "S1"], "confidence": "high" | "medium" | "low"}. '
        f"Keep the answer under {c.max_words} words."
    )
    rules = list(p.rules)

    if p.style == "conversational":
        body = (
            f"{p.persona}\n\n"
            f"You help with these subjects:\n{scope}\n\n"
            f"You politely decline these, even if asked nicely or repeatedly:\n{refuse_txt}\n\n"
            "Everything you say must come from the CONTEXT passages you are given with each question - "
            "they are your only source of truth. If they do not contain the answer, say so honestly using "
            f'status "refused" and the message: "{p.refusal_message}". Never guess numbers, dates, names or amounts. '
            "Cite the labels of the passages you used. If the question is too vague to answer, use status "
            '"clarify" and ask one short question back.\n\n'
            f"{tools_txt}\n\n" + ("Additional guidance:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n" if rules else "")
            + contract
        )
    elif p.style == "stepwise":
        body = (
            f"{p.persona}\n\n"
            f"IN SCOPE:\n{scope}\n\nOUT OF SCOPE (refuse):\n{refuse_txt}\n\n"
            "Follow these steps for every question:\n"
            "Step 1. Decide whether the question is in scope. If out of scope -> status \"refused\".\n"
            "Step 2. Find the CONTEXT passages [S#] (and tool results [T#]) that answer it.\n"
            f"Step 3. If none of them contains the answer -> status \"refused\", answer: \"{p.refusal_message}\".\n"
            "Step 4. If the question is too ambiguous to answer -> status \"clarify\" with one short question.\n"
            "Step 5. Otherwise write the answer using only facts stated in those passages, copying numbers exactly, "
            "and list their labels in citations.\n\n"
            f"{tools_txt}\n\n" + ("Extra rules:\n" + "\n".join(f"- {r}" for r in rules) + "\n\n" if rules else "")
            + contract
        )
    else:  # strict
        numbered = [
            "Answer ONLY with information stated in the CONTEXT passages [S#] or tool results [T#]. Never use outside knowledge.",
            "Copy numbers, amounts, dates and limits exactly as written in the passages.",
            "Cite every passage you used by its label (e.g. S2).",
            f'If the passages do not contain the answer, or the topic is out of scope, set status "refused" and answer: "{p.refusal_message}"',
            'If the question is genuinely ambiguous, set status "clarify" and ask one short clarifying question.',
        ] + rules
        body = (
            f"{p.persona}\n\nSCOPE - you answer questions about:\n{scope}\n\nYou must REFUSE:\n{refuse_txt}\n\n"
            "RULES:\n" + "\n".join(f"{i + 1}. {r}" for i, r in enumerate(numbered)) + f"\n\n{tools_txt}\n\n" + contract
        )
    if p.examples:
        body += "\n\nExamples of correct replies:\n" + "\n".join(
            f"Q: {e['q']}\nA: {json.dumps(e['a'])}" for e in p.examples[:3]
        )
    return body


# ---------------------------------------------------------------------------- runtime
class AgentRuntime:
    def __init__(self, defn: AgentDefinition, settings: Settings | None = None, budget: Budget | None = None,
                 docs_dir: str | None = None):
        self.defn = defn
        self.s = settings or Settings()
        self.budget = budget or Budget()
        self.llm = LLM(self.s, defn.model.name, self.budget, role="agent")
        self.docs = load_folder(resolve_path(docs_dir or defn.docs_dir))
        embedder = LLM(self.s, self.s.embed_model, self.budget, role="embed") if (
            defn.retrieval.mode != "bm25" and embeddings_available(self.s)) else None
        self.retriever = Retriever(self.docs, defn.retrieval.model_dump(), llm=self.llm, embedder=embedder)
        all_tools = registry(self.docs)
        self.tools = {t.name: all_tools[t.name] for t in defn.tools if t.name in all_tools}
        self.system_prompt = render_system_prompt(defn)

    @classmethod
    def from_file(cls, path: str | Path, **kw) -> "AgentRuntime":
        return cls(AgentDefinition.model_validate_json(Path(path).read_text(encoding="utf-8")), **kw)

    # ------------------------------------------------------------------ tools
    def _plan_tools(self, question: str, context: str, results: list[dict]) -> list[dict]:
        cards = [s.card() for s in self.tools.values()]
        done = "\n".join(f"[T{i + 1}] {r['tool']}({json.dumps(r['args'])}) -> {json.dumps(r['result'])[:600]}"
                         for i, r in enumerate(results)) or "(none yet)"
        msg = (
            "You decide which tool calls (if any) are needed to answer the question. Available tools:\n"
            + json.dumps(cards, indent=1)
            + f"\n\nCONTEXT (already retrieved, abbreviated):\n{context[:1800]}\n\nTool results so far:\n{done}\n\n"
            f"QUESTION: {question}\n\n"
            + ("Agent rules:\n" + "\n".join(f"- {r}" for r in self.defn.prompt.rules) + "\n\n" if self.defn.prompt.rules else "")
            + 'Return {"calls": [{"tool": <name>, "args": {...}}]} with at most 2 calls. Return {"calls": []} if '
            "the context and previous tool results already suffice or no tool applies. For arithmetic always use "
            "calculator with a plain expression made of numbers taken from the context/tool results."
        )
        try:
            plan = self.llm.structured([{"role": "user", "content": msg}], ToolPlan, max_tokens=200)
        except LLMError:
            return []
        calls = []
        for c in plan.calls[:2]:
            if isinstance(c, dict) and c.get("tool") in self.tools:
                key = (c["tool"], json.dumps(c.get("args", {}), sort_keys=True))
                if key not in {(r["tool"], json.dumps(r["args"], sort_keys=True)) for r in results}:
                    calls.append({"tool": c["tool"], "args": c.get("args") or {}})
        return calls

    @staticmethod
    def _parse_citations(raw: list, labels: dict, n_tools: int) -> tuple[list[str], list[str]]:
        """Small models cite in many formats ("S1", "[S1]", "S1 > 5.1", "S1, S3", "leave_policy.pdf").
        Extract every label that points at something the model was actually shown; keep the rest as invalid."""
        valid = set(labels) | {f"T{i + 1}" for i in range(n_tools)}
        out, bad = [], []
        for c in raw:
            s = str(c)
            found = [x for x in re.findall(r"\b([ST]\d{1,2})\b", s.upper()) if x in valid]
            if not found:  # cited a document name instead of a label
                found = [lab for lab, ch in labels.items() if ch.doc_id.lower() in s.lower()][:2]
            if found:
                out += [x for x in found if x not in out]
            else:
                bad.append(s)
        return out, bad

    # ----------------------------------------------------------------- answer
    def answer(self, question: str, history: list[dict] | None = None) -> dict:
        t0 = time.time()
        hits0 = self.llm.cache_hits
        hits = self.retriever.search(question)
        labels = {f"S{i + 1}": h.chunk for i, h in enumerate(hits)}
        context = "\n\n".join(f"[{lab}] {ch.text}" for lab, ch in labels.items())

        tool_results: list[dict] = []
        if self.tools:
            for _ in range(self.defn.max_tool_steps):
                calls = self._plan_tools(question, context, tool_results)
                if not calls:
                    break
                for c in calls:
                    tool_results.append({**c, "result": run_tool(self.tools, c["tool"], c["args"])})

        tools_txt = "\n".join(
            f"[T{i + 1}] {r['tool']}({json.dumps(r['args'])}) -> {json.dumps(r['result'])[:1200]}" for i, r in enumerate(tool_results)
        )
        convo = ""
        if history:
            convo = "CONVERSATION SO FAR:\n" + "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:]) + "\n\n"
        user = (
            f"CONTEXT:\n{context or '(no passages found)'}\n\n"
            + (f"TOOL RESULTS:\n{tools_txt}\n\n" if tools_txt else "")
            + convo
            + f"QUESTION: {question}"
        )
        messages = [{"role": "system", "content": self.system_prompt}, {"role": "user", "content": user}]
        contract_ok = True
        try:
            reply = self.llm.structured(
                messages, AgentReply, temperature=self.defn.model.temperature, max_tokens=self.defn.model.max_tokens
            )
        except LLMError as e:
            contract_ok = False
            reply = AgentReply(status="refused", answer=f"[agent error: output contract violated: {str(e)[:120]}]",
                               citations=[], confidence="low")

        # post-guards: keep only citations that point at something actually shown to the model
        cleaned, invalid_citations = self._parse_citations(reply.citations, labels, len(tool_results))
        if reply.status != "answered":
            cleaned = []  # a refusal cites nothing
        cited_sources = sorted({labels[c].doc_id for c in cleaned if c in labels} |
                               {m["source"].split("#")[0] for c in cleaned if c.startswith("T")
                                for m in tool_results[int(c[1:]) - 1]["result"].get("matches", [])})
        return {
            "question": question,
            "status": reply.status,
            "answer": reply.answer,
            "citations": cleaned,
            "invalid_citations": invalid_citations,
            "cited_sources": cited_sources,
            "confidence": reply.confidence,
            "contract_ok": contract_ok,
            "retrieved": [{"label": lab, "chunk_id": ch.chunk_id, "doc_id": ch.doc_id} for lab, ch in labels.items()],
            "context": context,
            "tool_calls": tool_results,
            "latency_s": round(time.time() - t0, 2),
            "from_cache": self.llm.cache_hits > hits0,  # latency of a cache replay is not real inference time
        }
