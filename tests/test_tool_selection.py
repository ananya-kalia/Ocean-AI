"""The factory must attach only the tools a brief needs, even when the model proposes everything."""
from pathlib import Path

from forgeai.docs import load_folder
from forgeai.generator import choose_retrieval, choose_tools
from forgeai.schemas import Requirements

ROOT = Path(__file__).resolve().parent.parent


class GreedyLLM:
    """Proposes every tool in the registry, with made-up evidence - worst case for the generator."""

    def structured(self, messages, cls, **kw):
        return cls(tools=[{"name": n, "reason": "could be useful", "evidence": "useful"}
                          for n in ("csv_lookup", "calculator", "weather", "current_date", "made_up_tool")])


def _req(brief: str, needs, ungroundable=()):
    return Requirements(agent_name="a", purpose="p", scope="s", audience="u", tone="t", must_answer_topics=["x"],
                        must_refuse_topics=["y"], needs=list(needs), ungroundable_topics=list(ungroundable),
                        # an unattended model-written default mentioning live data must NOT count
                        interview=[{"question": "q", "answer": "use live weather data and calculate totals",
                                    "answered_by": "default"}])


def test_hr_brief_gets_no_tools_even_from_greedy_llm():
    brief = (ROOT / "demos/hr_policy/brief.txt").read_text()
    docs = load_folder(ROOT / "demos/hr_policy/docs")
    req = _req(brief, ["live weather", "look up rows in the catalogue", "calculate totals"],
               ungroundable=["salary for current month"])
    tools, audit = choose_tools(GreedyLLM(), req, brief, docs, log=lambda *_: None)
    assert [t.name for t in tools] == []
    assert any("not in registry" in a["verdict"] for a in audit)


def test_spares_brief_gets_exactly_lookup_calculator_date():
    brief = (ROOT / "demos/ship_spares/brief.txt").read_text()
    docs = load_folder(ROOT / "demos/ship_spares/docs")
    tools, _ = choose_tools(GreedyLLM(), _req(brief, []), brief, docs, log=lambda *_: None)
    assert sorted(t.name for t in tools) == ["calculator", "csv_lookup", "current_date"]


def test_retrieval_profile_uses_clause_paragraphs():
    cfg = choose_retrieval(load_folder(ROOT / "demos/hr_policy/docs"), embeddings=True)
    assert cfg.chunk_size <= 180 and cfg.mode == "hybrid"
