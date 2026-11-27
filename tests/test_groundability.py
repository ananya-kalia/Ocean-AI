"""Regression test: on the edited HR documents two lenient 3B models both 'supported' a salary topic by quoting
a real but unrelated sentence (an allowance paid through payroll). The guard must still flag it."""
from pathlib import Path

from forgeai.docs import load_folder
from forgeai.intake import groundability_guard
from forgeai.retrieval import Retriever
from forgeai.schemas import Requirements, TopicSupport

ROOT = Path(__file__).resolve().parent.parent
REAL_BUT_UNRELATED = ("An internet allowance of USD 30 per month is paid through payroll to employees with an "
                      "approved hybrid arrangement.")


class LenientLLM:
    model = "lenient-stub"

    def structured(self, messages, cls, **kw):
        return cls(topic="x", status="supported", evidence_quote=REAL_BUT_UNRELATED, evidence_docs=[])


def test_real_quote_about_another_subject_is_not_support():
    docs = load_folder(ROOT / "demos/hr_policy/docs_v2")
    r = Retriever(docs, {"chunk_size": 160, "chunk_overlap": 25, "top_k": 5, "mode": "bm25"})
    req = Requirements(agent_name="a", purpose="p", scope="s", audience="u", tone="t",
                       must_answer_topics=["salary for current month", "working from home policy"],
                       must_refuse_topics=["x"])
    out = groundability_guard(LenientLLM(), req, docs, r, log=lambda *_: None, auditor=LenientLLM())
    assert out.ungroundable_topics == ["salary for current month"]
    assert "working from home policy" in out.must_answer_topics
    assert isinstance(out.groundability[0], TopicSupport)
