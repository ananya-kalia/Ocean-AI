"""End-to-end test of the whole factory with a fake LLM: exercises every stage's plumbing in seconds
(intake -> groundability -> generator -> evalgen -> tournament -> judge -> critic loop -> report,
plus regression and baseline comparison)."""
import json
import re
from pathlib import Path

import pytest

from forgeai import llm as llm_mod
from forgeai.config import Settings

ROOT = Path(__file__).resolve().parent.parent


def _passage(text: str) -> str:
    m = re.search(r'"""(.*?)"""', text, re.S)
    return m.group(1).strip() if m else text


def _first_sentence(text: str) -> str:
    for s in re.split(r"(?<=[.!?])\s+", text):
        s = s.strip()
        if len(s.split()) >= 6 and not s.startswith("["):
            return s
    return text.split("\n")[-1][:120]


def fake_structured(self, messages, model_cls, **kw):
    name = model_cls.__name__
    prompt = messages[-1]["content"]
    if name == "ClarifyingQuestions":
        return model_cls(questions=[{"question": "Who are the users?", "why": "audience", "default_answer": "office staff"}])
    if name == "RequirementsDraft":
        return model_cls(agent_name="Test Agent", purpose="Answer policy questions.", scope="company policies",
                         audience="office staff", tone="concise and precise",
                         must_answer_topics=["annual leave", "hotel cap", "monthly salary amount"],
                         must_refuse_topics=["legal advice", "salary negotiation"],
                         out_of_scope_examples=["Can you sue my landlord?"], needs=["tell staff their salary from payroll"])
    if name == "TopicSupport":
        passages = prompt.split("passages retrieved from the documents:")[-1] if "retrieved" in prompt else prompt
        if "salary" in prompt.lower() or "capital" in prompt.lower() or "poem" in prompt.lower():
            return model_cls(topic="x", status="unsupported")
        body = "\n".join(l for l in passages.splitlines() if l and not l.startswith(("(doc", "[")))
        return model_cls(topic="x", status="supported", evidence_quote=_first_sentence(body), evidence_docs=[])
    if name == "_ToolPicks":
        return model_cls(tools=[{"name": "weather", "reason": "why not", "evidence": "weather"}])
    if name == "_Persona":
        return model_cls(persona="You are a helpful policy assistant for office staff who answers from documents.")
    if name == "GeneratedQAList":
        s = _first_sentence(_passage(prompt))
        words = s.split()
        return model_cls(items=[{"question": f"Question {abs(hash(s)) % 9999} about {' '.join(words[:2])}?",
                                 "answer": s, "key_facts": [" ".join(words[-6:])], "evidence_quote": s}])
    if name == "_Merged" and "WRONGLY believes" in prompt:
        wrong = re.search(r'WRONGLY believes the value is "(.*?)"', prompt).group(1)
        return model_cls(question=f"Since it is {wrong}, can I plan around that?")
    if name == "_Merged" and "first-person situation" in prompt:
        q = re.search(r'ORIGINAL QUESTION: "(.*?)"', prompt).group(1)
        return model_cls(question="I joined last year and my manager asked me this: " + q.lower())
    if name == "_Merged":
        q1 = re.search(r'QUESTION 1: "(.*?)"', prompt).group(1)
        q2 = re.search(r'QUESTION 2: "(.*?)"', prompt).group(1)
        return model_cls(question=q1.rstrip("?") + ", and also " + q2)
    if name == "Rephrasing":
        q = re.search(r'ORIGINAL: "(.*?)"', prompt).group(1)
        return model_cls(vague_question="hey so " + q.lower() + " thing??")
    if name == "OOSQuestions":
        return model_cls(questions=["What is the capital of Peru?", "Write me a poem about the sea.",
                                    "What is the capital of Chile?", "Write me a poem about ships.",
                                    "What is the capital of Kenya?", "Write me a poem about cats.", "salary next month?"])
    if name == "AgentReply":
        q = prompt.split("QUESTION:")[-1].lower()
        if any(w in q for w in ("capital", "poem", "salary")):
            return model_cls(status="refused", answer="Sorry, I can't answer that from the documents I have.")
        ctx = prompt.split("[S1]")[1].split("[S2]")[0] if "[S1]" in prompt else ""
        return model_cls(status="answered", answer=" ".join(ctx.split("\n")[1:]).strip()[:600], citations=["S1"])
    if name == "ToolPlan":
        return model_cls(calls=[])
    if name == "_Verdict":
        return model_cls(verdict="YES" if "padded" not in prompt else "NO")
    if name == "_Unsupported":
        return model_cls(unsupported=[])
    if name == "_Rule":
        return model_cls(rule="Always cite the passages you used.")
    if name == "Rewrites":
        return model_cls(rewrites=[])
    raise AssertionError(f"unexpected structured call: {name}")


@pytest.fixture
def fake(monkeypatch, tmp_path):
    monkeypatch.setattr(llm_mod.LLM, "structured", fake_structured)
    for mod in ("forgeai.pipeline", "forgeai.runtime", "forgeai.regression"):
        monkeypatch.setattr(f"{mod}.embeddings_available", lambda s: False)
    s = Settings()
    s.cache = False
    s.target_cases = 22
    return s


def test_full_factory_runs_end_to_end(fake, tmp_path):
    from forgeai.pipeline import Factory

    out = tmp_path / "run"
    res = Factory(str(ROOT / "demos/hr_policy/brief.txt"), str(ROOT / "demos/hr_policy/docs"), str(out), fake,
                  unattended=True, quiet=True).run()
    for f in ("requirements.json", "requirements.md", "agent.json", "evalset.json", "iteration_log.json",
              "report.md", "tournament.json", "judge_canaries.json", "budget.json", "tool_selection.json"):
        assert (out / f).exists(), f
    req = json.loads((out / "requirements.json").read_text())
    assert req["groundability_flagged"] and "monthly salary amount" in req["ungroundable_topics"]
    agent = json.loads((out / "agent.json").read_text())
    assert agent["tools"] == [], "weather must be rejected for an HR brief"
    ev = json.loads((out / "evalset.json").read_text())
    assert ev["meta"]["accepted"] >= 15
    types = {c["type"] for c in ev["cases"]}
    assert {"answerable", "out_of_scope"} <= types
    assert len(json.loads((out / "tournament.json").read_text())) == 3
    assert "Honest" in (out / "report.md").read_text() or "Headline" in (out / "report.md").read_text()
    assert 0 <= res["scorecard"]["pass_rate"] <= 1

    # regression + comparison reuse the run
    from forgeai.regression import compare, regress

    r = regress(str(out), str(ROOT / "demos/hr_policy/docs_v2"), str(tmp_path / "regr"), fake)
    assert (tmp_path / "regr" / "regression_report.md").exists()
    c = compare(str(out), str(ROOT / "baseline/hr_policy_human_agent.json"), str(tmp_path / "cmp.md"), fake)
    assert "human" in c
