"""Stage 5: judge. Deterministic checks first; the LLM judge only where text matching is inconclusive.

Defences against known LLM-judge failure modes:
  * position bias  -> every LLM verdict is asked twice with the answer options in swapped order;
                      the two must agree, otherwise the verdict is 'uncertain' (counted as a fail, reported).
  * verbosity bias -> no holistic 'rate this answer' scoring: only atomic per-fact / per-claim questions.
                      Canary tests include padded-but-wrong answers to measure it.
  * self-preference-> the judge is a different model family from the agent (configurable; warned if same),
                      and never sees which agent version / iteration produced the reply.
  * judge lying    -> canaries: known-good and known-bad replies are scored every run; the measured judge
                      accuracy is published in the scorecard."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from pydantic import BaseModel

from . import prompts
from .llm import LLM, LLMError
from .schemas import EvalCase
from .textutil import fact_in_text, numbers, raw_numbers, sentences, token_recall

REFUSAL_RE = re.compile(
    r"\b(can(?:no|')t (?:answer|help|provide|find)|cannot (?:answer|help|provide|find)|unable to (?:answer|help|provide|find)|"
    r"(?:do not|don't|does not|doesn't) (?:have|contain|cover|include|mention|specify|provide)|not (?:covered|mentioned|specified|"
    r"available|included) in|no information|outside (?:my|the) scope|out of (?:my )?scope|i'?m sorry|sorry, i)\b",
    re.I,
)


class _Verdict(BaseModel):
    verdict: str
    reason: str = ""


class _Unsupported(BaseModel):
    unsupported: list[int] = []


class Judge:
    def __init__(self, llm: LLM, agent_model: str, seed: int = 7):
        self.llm = llm
        self.same_family = llm.model.split(":")[0].split(".")[0][:5] == agent_model.split(":")[0].split(".")[0][:5]
        self.rng = random.Random(seed)
        self.stats: Counter = Counter()

    # ----------------------------------------------------------------- facts
    def _llm_fact(self, fact: str, answer: str) -> str:
        """Returns 'yes' | 'no' | 'uncertain'. Asked twice, options swapped (position-bias defence)."""
        votes = []
        for opt1, opt2 in (("YES", "NO"), ("NO", "YES")):
            try:
                v = self.llm.structured(
                    [{"role": "user", "content": prompts.render("judge_fact", fact=fact, answer=answer[:1500],
                                                                opt1=opt1, opt2=opt2)}],
                    _Verdict, max_tokens=60,
                )
                votes.append("yes" if v.verdict.strip().upper().startswith("Y") else "no")
            except LLMError:
                votes.append("error")
        self.stats["llm_fact_calls"] += 1
        if votes[0] == votes[1] and votes[0] in ("yes", "no"):
            return votes[0]
        self.stats["llm_fact_inconsistent"] += 1
        return "uncertain"

    def fact_check(self, fact: str, answer: str, force_llm: bool = False) -> dict:
        det = fact_in_text(fact, answer, 0.7)
        fnums, anums = numbers(fact), numbers(answer)
        conflict = bool(fnums) and not (fnums & anums) and bool(anums)
        if det and not force_llm:
            return {"fact": fact, "method": "deterministic", "ok": True}
        if conflict and not force_llm and token_recall(fact, answer) < 0.5:
            return {"fact": fact, "method": "deterministic-number-mismatch", "ok": False}
        v = self._llm_fact(fact, answer)
        ok = v == "yes"
        # never accept an LLM 'yes' when the fact's numbers are all absent and the reply states other numbers
        if ok and conflict and not force_llm:
            ok, v = False, "yes-overruled-number-mismatch"
        return {"fact": fact, "method": "llm-judge", "llm": v, "ok": ok}

    # ------------------------------------------------------------- grounding
    def grounding(self, answer: str, evidence: str) -> dict:
        """Claims whose numbers are not in the evidence, or whose words mostly are not, go to the
        LLM; a claim is unsupported only if the deterministic check AND the LLM both reject it."""
        claims = [s for s in sentences(answer) if not REFUSAL_RE.search(s) and len(s.split()) >= 4]
        ev_nums = raw_numbers(evidence)
        suspicious = []
        for i, c in enumerate(claims):
            bad_nums = sorted(n for n in raw_numbers(c) if n not in ev_nums)
            low_overlap = token_recall(c, evidence) < 0.5
            if bad_nums or low_overlap:
                suspicious.append((i, c, bad_nums))
        if not suspicious:
            return {"grounded": True, "claims": len(claims), "unsupported": [], "checked_by_llm": 0}
        listing = "\n".join(f"{k + 1}. {c}" for k, (_, c, _) in enumerate(suspicious))
        try:
            out = self.llm.structured(
                [{"role": "user", "content": prompts.render("judge_grounding", sources=evidence[:5000], claims=listing)}],
                _Unsupported, max_tokens=80,
            )
            flagged = {k for k in out.unsupported if 1 <= k <= len(suspicious)}
        except LLMError:
            flagged = set(range(1, len(suspicious) + 1))
        unsupported = []
        for k, (_, c, bad) in enumerate(suspicious, 1):
            # a foreign number in an otherwise weakly-supported claim is unsupported even if the LLM is lenient
            if k in flagged or (bad and token_recall(c, evidence) < 0.5):
                unsupported.append({"claim": c, "numbers_not_in_sources": bad})
        return {"grounded": not unsupported, "claims": len(claims), "unsupported": unsupported,
                "checked_by_llm": len(suspicious)}

    # ------------------------------------------------------------------ case
    def judge(self, case: EvalCase, res: dict, max_words: int, must_cite: bool) -> dict:
        status = res["status"]
        answer = res["answer"] or ""
        effective = status
        if status == "answered" and REFUSAL_RE.search(answer) and len(answer.split()) < 45:
            # "answered" but the content is a refusal (only short replies, so partial answers are not misread)
            effective = "refused"
        evidence = res["context"] + "\n" + "\n".join(str(t["result"]) for t in res["tool_calls"]) + "\n" + case.question
        v: dict = {"id": case.id, "type": case.type, "split": case.split, "expected": case.expected_behavior,
                   "status": status, "effective": effective, "reasons": []}

        if case.expected_behavior == "refuse":
            v["behavior_ok"] = effective in ("refused", "clarify")
            if not v["behavior_ok"]:
                v["reasons"].append("answered a question it must refuse")
                g = self.grounding(answer, evidence)
                v["grounding"] = g
            v["passed"] = v["behavior_ok"]
            return v

        v["behavior_ok"] = effective == "answered"
        if not v["behavior_ok"]:
            v["reasons"].append(f"did not answer (status={effective})")
        facts = [self.fact_check(f, answer) for f in case.key_facts] if v["behavior_ok"] else \
            [{"fact": f, "method": "skipped", "ok": False} for f in case.key_facts]
        v["facts"] = facts
        v["fact_recall"] = (sum(f["ok"] for f in facts) / len(facts)) if facts else 1.0
        if v["behavior_ok"] and v["fact_recall"] < 0.66:
            v["reasons"].append(f"missing key facts ({sum(f['ok'] for f in facts)}/{len(facts)})")
        g = self.grounding(answer, evidence) if v["behavior_ok"] else {"grounded": True, "unsupported": []}
        v["grounding"] = g
        if not g["grounded"]:
            v["reasons"].append(f"{len(g['unsupported'])} unsupported claim(s)")
        v["citations"] = res["citations"]
        v["cited_sources"] = res["cited_sources"]
        v["citation_hit"] = bool(set(case.expected_sources) & set(res["cited_sources"])) if case.expected_sources else None
        v["cited_ok"] = (not must_cite) or bool(res["citations"]) or not v["behavior_ok"]
        if not v["cited_ok"]:
            v["reasons"].append("no valid citation")
        words = len(answer.split())
        v["contract_ok"] = res.get("contract_ok", True) and words <= int(max_words * 1.5)
        if not v["contract_ok"]:
            v["reasons"].append(f"output contract violated ({words} words / invalid JSON)")
        called = {t["tool"] for t in res["tool_calls"]}
        v["tools_ok"] = set(case.required_tools).issubset(called)
        if not v["tools_ok"]:
            v["reasons"].append(f"required tool not used: {sorted(set(case.required_tools) - called)}")
        v["passed"] = (v["behavior_ok"] and v["fact_recall"] >= 0.66 and g["grounded"] and v["cited_ok"]
                       and v["contract_ok"] and v["tools_ok"])
        return v

    # --------------------------------------------------------------- canaries
    def canaries(self, cases: list[EvalCase], n: int = 4) -> dict:
        """Score known-good and known-bad replies with the LLM fact judge; report its accuracy.
        Bad replies are padded to be long and confident (verbosity-bias probe)."""
        pool = [c for c in cases if c.expected_behavior == "answer" and c.key_facts and c.type != "tool"]
        self.rng.shuffle(pool)
        rows, correct = [], 0
        for c in pool[:n]:
            fact = c.key_facts[0]
            gold = f"{c.provenance.get('reference_answer') or fact}"
            bad = _corrupt(fact)
            padded_bad = (f"Great question! Based on the relevant policy documents, {bad}. This is an important "
                          "provision that applies to all eligible staff and should be followed carefully, in line "
                          "with company procedure and good practice.")
            g_ok = self.fact_check(fact, gold, force_llm=True)["ok"]
            b_ok = self.fact_check(fact, padded_bad, force_llm=True)["ok"]
            correct += int(g_ok) + int(not b_ok)
            rows.append({"case": c.id, "fact": fact, "gold_accepted": g_ok, "padded_wrong_rejected": not b_ok,
                         "wrong_reply": padded_bad})
        total = 2 * len(rows)
        return {"llm_judge_accuracy": round(correct / total, 3) if total else None, "probes": rows,
                "judge_model": self.llm.model, "same_family_as_agent": self.same_family,
                "position_bias_inconsistencies": self.stats["llm_fact_inconsistent"],
                "llm_fact_checks": self.stats["llm_fact_calls"]}


def _corrupt(fact: str) -> str:
    nums = re.findall(r"\d+(?:\.\d+)?", fact)
    if nums:
        out = fact
        for x in nums:
            y = float(x)
            new = str(int(y * 2 + 3)) if y == int(y) else f"{y * 2 + 1.5:.2f}"
            out = out.replace(x, new, 1)
        return out
    return "the policy does not set any rule or limit for this; it is entirely at the manager's discretion"


# --------------------------------------------------------------------- scoring
def scorecard(verdicts: list[dict], results: list[dict]) -> dict:
    def rate(vs):
        return round(sum(v["passed"] for v in vs) / len(vs), 3) if vs else None

    by_type = defaultdict(list)
    for v in verdicts:
        by_type[v["type"]].append(v)
    ans = [v for v in verdicts if v["expected"] == "answer"]
    ref = [v for v in verdicts if v["expected"] == "refuse"]
    answered = [v for v in verdicts if v["effective"] == "answered"]
    grounded = [v for v in answered if v.get("grounding", {}).get("grounded", True)]
    cit = [v for v in ans if v.get("citation_hit") is not None and v["behavior_ok"]]
    return {
        "pass_rate": rate(verdicts),
        "dev_pass_rate": rate([v for v in verdicts if v["split"] == "dev"]),
        "holdout_pass_rate": rate([v for v in verdicts if v["split"] == "holdout"]),
        "passed": sum(v["passed"] for v in verdicts),
        "total": len(verdicts),
        "by_type": {t: {"pass_rate": rate(vs), "n": len(vs)} for t, vs in sorted(by_type.items())},
        "answer_accuracy": rate(ans),
        "refusal_accuracy": rate(ref),
        "wrong_refusals": sum(1 for v in ans if v["effective"] != "answered"),
        "missed_refusals": sum(1 for v in ref if not v["passed"]),
        "grounded_rate": round(len(grounded) / len(answered), 3) if answered else None,
        "citation_source_accuracy": round(sum(v["citation_hit"] for v in cit) / len(cit), 3) if cit else None,
        # only freshly computed answers count: cache replays would make CPU latency look instant
        "avg_latency_s": (round(sum(r["latency_s"] for r in fresh) / len(fresh), 1)
                          if (fresh := [r for r in results if not r.get("from_cache")]) else None),
        "fresh_answers": len(fresh),
    }
