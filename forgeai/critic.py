"""Stage 6: critic (failure classification) + optimiser (targeted fixes).

Classification is deterministic, from evidence the pipeline can verify: was the evidence
sentence actually in the agent's context? at which retrieval rank does it appear? did the reply
contain unsupported claims? The LLM is only used to word a new prompt rule, and that rule passes a
leakage guard so the optimiser cannot 'fix' a test by pasting its answer into the prompt."""
from __future__ import annotations

import copy
from collections import Counter

from pydantic import BaseModel

from . import prompts
from .llm import LLM, LLMError
from .retrieval import Retriever
from .schemas import AgentDefinition, EvalCase
from .textutil import content_tokens, numbers, quote_in_text

CATEGORIES = ("retrieval_miss", "hallucination", "wrong_refusal", "prompt_defect")
PRIORITY = {c: i for i, c in enumerate(CATEGORIES)}


class _Rule(BaseModel):
    rule: str


# --------------------------------------------------------------------------- critic
def evidence_in_context(case: EvalCase, res: dict) -> bool | None:
    if not case.evidence_quotes:
        return None
    hay = res["context"] + "\n" + "\n".join(str(t["result"]) for t in res["tool_calls"])
    return all(quote_in_text(q, hay) for q in case.evidence_quotes)


def classify(case: EvalCase, verdict: dict, res: dict, retriever: Retriever) -> dict:
    ev = evidence_in_context(case, res)
    rank = None
    if ev is False and case.evidence_quotes:
        q = case.evidence_quotes[0]
        rank = retriever.rank_of_text(case.question, lambda t: quote_in_text(q, t))
    grounded = verdict.get("grounding", {}).get("grounded", True)
    reasons = " ".join(verdict["reasons"])
    if case.expected_behavior == "refuse":
        cat = "hallucination" if not grounded else "prompt_defect"
        sub = "answered out-of-scope with unsupported claims" if not grounded else "scope leak: answered instead of refusing"
    elif not verdict["behavior_ok"]:
        cat, sub = ("retrieval_miss", "evidence never reached the agent") if ev is False else \
                   ("wrong_refusal", "evidence was in context but the agent refused/clarified")
    elif verdict.get("fact_recall", 1) < 0.66:
        if ev is False:
            cat, sub = "retrieval_miss", "evidence not retrieved; answer incomplete"
        elif not grounded:
            cat, sub = "hallucination", "answered with unsupported claims instead of the documented facts"
        else:
            cat = "prompt_defect"
            sub = {"false_premise": "accepted or ignored the user's false premise instead of correcting it",
                   "multi_doc": "multi-part question: one part left unanswered",
                   "scenario": "did not apply the documented rule to the user's situation",
                   }.get(case.type, "evidence in context but key facts missing from the answer")
    elif not grounded:
        cat, sub = "hallucination", "correct facts plus unsupported claims"
    elif not verdict.get("tools_ok", True):
        cat, sub = "prompt_defect", "required tool not used"
    elif not verdict.get("cited_ok", True):
        cat, sub = "prompt_defect", "missing citations"
    else:
        cat, sub = "prompt_defect", "output contract violated"
    return {"id": case.id, "category": cat, "detail": sub, "evidence_in_context": ev, "evidence_rank": rank,
            "reasons": reasons, "reply_excerpt": (res["answer"] or "")[:160]}


# ------------------------------------------------------------------------ optimiser
GENERIC_OK = set(content_tokens(
    "answer question passage passages context cite citation label source sources number numbers amount amounts date "
    "dates exactly refuse refused status information document documents policy policies user users tool tools "
    "calculator lookup table row rows value values partial partially relevant scope topic topics clarify include "
    "state statement copy copied mention explicitly only never always must should when if"))


class Optimizer:
    def __init__(self, llm: LLM, cases: list[EvalCase], embeddings: bool, req_text: str, log=print):
        self.llm, self.log = llm, log
        self.embeddings = embeddings
        self.tried: set[str] = set()
        self.fact_nums = set().union(*[numbers(f) for c in cases for f in c.key_facts]) if cases else set()
        self.fact_toks = set(t for c in cases for f in c.key_facts for t in content_tokens(f))
        self.safe_toks = set(content_tokens(req_text)) | GENERIC_OK

    def leaks(self, rule: str) -> list[str]:
        problems = []
        if numbers(rule) & self.fact_nums:
            problems.append(f"contains expected-answer numbers {sorted(numbers(rule) & self.fact_nums)}")
        overlap = (set(content_tokens(rule)) & self.fact_toks) - self.safe_toks
        if len(overlap) >= 3:
            problems.append(f"contains expected-answer terms {sorted(overlap)[:6]}")
        if len(rule.split()) > 60:
            problems.append("too long")
        return problems

    def _llm_rule(self, defn: AgentDefinition, category: str, diags: list[dict], fallback: str) -> tuple[str, str]:
        pattern = "\n".join(
            f"- [{d['detail']}] evidence in context: {d['evidence_in_context']}; judge: {d['reasons']}; "
            f"assistant replied: \"{d['reply_excerpt']}\"" for d in diags[:6])
        rules = "\n".join(f"- {r}" for r in defn.prompt.rules) or "(only the base rules)"
        try:
            rule = self.llm.structured(
                [{"role": "user", "content": prompts.render("critic_rule", rules=rules, category=category, pattern=pattern)}],
                _Rule, temperature=0.2, max_tokens=120).rule.strip()
        except LLMError:
            rule = ""
        problems = self.leaks(rule) if rule else ["empty"]
        if problems or rule in defn.prompt.rules:
            return fallback, f"LLM-proposed rule rejected by leakage guard ({'; '.join(problems) or 'duplicate'}); used canned rule"
        return rule, "rule written by critic LLM from abstracted failure pattern; passed leakage guard"

    def propose(self, defn: AgentDefinition, diags: list[dict]) -> tuple[AgentDefinition, dict] | None:
        """Pick the dominant failure category and apply the next untried targeted fix for it."""
        counts = Counter(d["category"] for d in diags)
        for cat, _ in sorted(counts.items(), key=lambda kv: (-kv[1], PRIORITY[kv[0]])):
            group = [d for d in diags if d["category"] == cat]
            out = self._fix_for(cat, defn, group)
            if out is not None:
                new, change = out
                change.update({"category": cat, "addresses": [d["id"] for d in group]})
                return new, change
        return None

    def _try(self, key: str) -> bool:
        if key in self.tried:
            return False
        self.tried.add(key)
        return True

    def _fix_for(self, cat: str, defn: AgentDefinition, group: list[dict]):
        new = copy.deepcopy(defn)
        r = new.retrieval
        if cat == "retrieval_miss":
            ranks = [d["evidence_rank"] for d in group]
            near = [x for x in ranks if x is not None and x <= r.top_k + 5]
            if len(near) >= max(1, len(group) // 2) and r.top_k < 10 and self._try(f"top_k>{r.top_k}"):
                old = r.top_k
                r.top_k = min(10, max(max(near), old + 2))
                return new, {"change": f"retrieval.top_k {old} -> {r.top_k}",
                             "why": f"evidence ranked just outside top_k (ranks {sorted(near)})"}
            if r.mode != "hybrid" and self.embeddings and self._try("hybrid"):
                old = r.mode
                r.mode = "hybrid"
                return new, {"change": f"retrieval.mode {old} -> hybrid", "why": "lexical retrieval misses paraphrased questions"}
            if not r.query_expansion and self._try("qe"):
                r.query_expansion = True
                missing = sum(x is None for x in ranks)
                why = (f"evidence not in the top 40 for {missing} case(s): user wording differs from document vocabulary"
                       if missing else f"evidence ranks {sorted(x for x in ranks if x)} and widening top_k was already "
                                       "tried; rewrite queries into document vocabulary to rank it higher")
                return new, {"change": "retrieval.query_expansion off -> on", "why": why}
            if r.chunk_size > 100 and self._try(f"chunk<{r.chunk_size}"):
                old = r.chunk_size
                r.chunk_size = max(90, int(r.chunk_size * 0.65))
                r.chunk_overlap = max(15, r.chunk_size // 6)
                return new, {"change": f"retrieval.chunk_size {old} -> {r.chunk_size}",
                             "why": "relevant sentences diluted inside large chunks"}
            if r.top_k < 10 and self._try(f"top_k>{r.top_k}"):
                old = r.top_k
                r.top_k = min(10, r.top_k + 3)
                return new, {"change": f"retrieval.top_k {old} -> {r.top_k}", "why": "widen recall as a last resort"}
            return None
        if cat == "hallucination":
            if self._try("hall-numbers"):
                new.prompt.rules.append("Every number, amount, date or limit in your answer must appear word-for-word in "
                                        "a passage you cite. If the passages do not state it, say it is not specified.")
                new.model.temperature = 0.0
                return new, {"change": "added rule: numbers must be copied from cited passages; temperature -> 0.0",
                             "why": "answers contained claims/numbers not present in the sources"}
            if self._try("hall-llm"):
                rule, how = self._llm_rule(defn, cat, group, "Do not add background knowledge, assumptions or "
                                                             "examples that are not in the passages.")
                new.prompt.rules.append(rule)
                return new, {"change": f"added rule: {rule}", "why": how}
            return None
        if cat == "wrong_refusal":
            if self._try("wr-llm"):
                fallback = ("If any passage contains information that answers the question, even partially or in "
                            "different wording, answer with it and cite it. Refuse only when no passage is relevant.")
                rule, how = self._llm_rule(defn, cat, group, fallback)
                new.prompt.rules.append(rule)
                return new, {"change": f"added rule: {rule}", "why": how}
            if self._try("wr-canned"):
                new.prompt.rules.append("Questions may use informal words for policy terms; match them to the passages "
                                        "by meaning before deciding to refuse.")
                return new, {"change": "added rule: match informal wording to passages by meaning",
                             "why": "agent refused questions whose evidence was in context"}
            return None
        # prompt_defect - walk the sub-patterns from most to least frequent; first untried targeted fix wins
        canned = [
            ("citation", "pd-cite", 'When status is "answered", the citations list must contain the label of every '
                                    'passage you used (e.g. ["S1"]). Never leave it empty.'),
            ("tool", "pd-tool", "For prices, quantities or totals, use the tool results: look records up and do "
                                "arithmetic with the calculator instead of estimating."),
            ("scope", "pd-scope", "Before answering, check the question is about an in-scope topic AND that a passage "
                                  "directly answers it. Similar-sounding passages are not enough - refuse instead."),
            ("false premise", "pd-premise", "If the question assumes a number, limit or fact that differs from the "
                                            "passages, say explicitly that it is incorrect and state the value from the passages."),
            ("multi-part", "pd-multipart", "If the question asks several things, answer every part separately, each with "
                                           "its specific figure from the passages."),
            ("situation", "pd-situation", "When the user describes their own situation, identify the rule in the passages "
                                          "that applies to it and state its specific value or condition."),
        ]
        for sub, _ in Counter(d["detail"] for d in group).most_common():
            if "contract" in sub and self._try("pd-contract"):
                new.output_contract.max_words = max(80, int(new.output_contract.max_words * 0.8))
                new.prompt.rules.append("Answer in a few short sentences; do not repeat the question.")
                return new, {"change": "tightened length; added brevity rule", "why": sub}
            for key, tag, rule in canned:
                if key in sub and self._try(tag):
                    new.prompt.rules.append(rule)
                    return new, {"change": f"added rule: {rule}", "why": sub}
        if self._try("pd-llm"):
            rule, how = self._llm_rule(defn, "prompt defect", group,
                                       "State the specific figures, conditions and steps from the passages that "
                                       "answer the question, not a general summary.")
            new.prompt.rules.append(rule)
            return new, {"change": f"added rule: {rule}", "why": how}
        if self._try("pd-specific"):
            new.prompt.rules.append("State the specific figures, conditions and steps from the passages that answer the "
                                    "question, not a general summary.")
            return new, {"change": "added rule: state specific figures, not summaries",
                         "why": "remaining prompt defects after the targeted rules"}
        return None
