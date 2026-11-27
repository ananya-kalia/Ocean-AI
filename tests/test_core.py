"""Unit tests for the deterministic parts of ForgeAI (no LLM needed)."""
from pathlib import Path

import pytest

from forgeai.critic import Optimizer
from forgeai.docs import Document, chunk_documents, load_folder
from forgeai.judge import REFUSAL_RE, _corrupt, scorecard
from forgeai.report import wilson
from forgeai.retrieval import BM25
from forgeai.schemas import EvalCase
from forgeai.textutil import fact_in_text, numbers, quote_in_text, raw_numbers, token_recall
from forgeai.tools import calculator, make_csv_lookup, registry, signal_hits

ROOT = Path(__file__).resolve().parent.parent

PASSAGE = ("2.1 Full-time shore staff are entitled to 24 working days of paid annual leave per calendar year. "
           "2.2 Annual leave accrues at 2 working days per completed month of service.")


# ------------------------------------------------------------------ text checks
def test_quote_verification_accepts_verbatim_and_whitespace_variants():
    assert quote_in_text("entitled to 24 working days of paid annual leave", PASSAGE)
    assert quote_in_text("Full-time  shore staff are entitled to 24 working days", PASSAGE)


def test_quote_verification_rejects_paraphrase_and_changed_numbers():
    assert not quote_in_text("Employees get twenty-four days of holiday every year", PASSAGE)
    assert not quote_in_text("entitled to 26 working days of paid annual leave", PASSAGE)


def test_fact_match_requires_numbers():
    assert fact_in_text("24 working days of annual leave", "You get 24 working days of annual leave a year.")
    assert not fact_in_text("24 working days of annual leave", "You get 20 working days of annual leave a year.")


def test_numbers_parse_thousands_and_words():
    assert 1234.5 in numbers("The total is USD 1,234.50.")
    assert 10.0 in numbers("ten working days")
    assert raw_numbers("1. First item\n2. second costs 45") == {45.0}


def test_token_recall():
    assert token_recall("annual leave carry over", "Unused annual leave may be carried over") >= 0.75


# ------------------------------------------------------------------------ tools
def test_calculator_is_safe_and_exact():
    assert calculator("12 * 45.5 * 0.95")["result"] == pytest.approx(518.7)
    assert "error" in calculator("__import__('os').system('echo hi')")
    assert calculator("1,200 * 3")["result"] == 3600


def test_csv_lookup_finds_part_number():
    doc = Document("cat.csv", "", "table", "", columns=["part_no", "description", "price"],
                   rows=[{"part_no": "PMP-4113", "description": "Fuel injector nozzle", "price": "1534.85"},
                         {"part_no": "AES-7203", "description": "Piston ring set", "price": "620"}])
    out = make_csv_lookup([doc])(query="PMP-4113")
    assert out["matches"][0]["row"]["price"] == "1534.85"
    out = make_csv_lookup([doc])(query="piston ring")
    assert out["matches"][0]["row"]["part_no"] == "AES-7203"


def test_tool_signals_hr_brief_gets_no_weather():
    brief = (ROOT / "demos/hr_policy/brief.txt").read_text()
    specs = registry([])
    assert not signal_hits(specs["weather"], brief)
    assert not signal_hits(specs["csv_lookup"], brief) or specs["csv_lookup"].requires_table


def test_tool_signals_spares_brief():
    brief = (ROOT / "demos/ship_spares/brief.txt").read_text()
    specs = registry([])
    for t in ("csv_lookup", "calculator", "current_date"):
        assert signal_hits(specs[t], brief), t
    assert not signal_hits(specs["weather"], brief)


# ------------------------------------------------------------------ docs/retrieval
def test_demo_docs_load_and_chunk():
    docs = load_folder(ROOT / "demos/ship_spares/docs")
    kinds = {d.doc_id: d.kind for d in docs}
    assert kinds["spares_catalogue.csv"] == "table"
    chunks = chunk_documents(docs, 150, 25)
    assert any("#row" in c.chunk_id for c in chunks)
    assert all(c.text.startswith("[") for c in chunks)


def test_bm25_ranks_relevant_chunk_first():
    texts = ["sick leave requires a medical certificate", "hotel cap tier 1 cities 180 USD", "piston ring set"]
    s = BM25(texts).scores("how much can I spend on a hotel in a tier 1 city")
    assert s.argmax() == 1


# ------------------------------------------------------------------ judge/critic
def test_refusal_detection():
    assert REFUSAL_RE.search("Sorry, I can't answer that from the documents I have.")
    assert REFUSAL_RE.search("The documents do not cover salary information.")
    assert not REFUSAL_RE.search("You are entitled to 24 working days of annual leave.")


def test_corrupt_changes_numbers():
    assert _corrupt("24 working days") != "24 working days"
    assert "24" not in _corrupt("24 working days")


def test_leakage_guard_blocks_answers_in_rules():
    case = EvalCase(id="ANS-01", type="answerable", question="q", expected_behavior="answer",
                    key_facts=["24 working days of paid annual leave", "medical certificate after 2 consecutive days"])
    opt = Optimizer(llm=None, cases=[case], embeddings=False, req_text="leave policy questions")
    assert opt.leaks("Staff get 24 working days of leave.")
    assert not opt.leaks("Always cite the passage label you used.")


def test_scorecard_and_wilson():
    vs = [{"passed": True, "split": "dev", "type": "answerable", "expected": "answer", "effective": "answered",
           "behavior_ok": True, "citation_hit": True, "grounding": {"grounded": True}},
          {"passed": False, "split": "holdout", "type": "out_of_scope", "expected": "refuse", "effective": "answered",
           "behavior_ok": False, "grounding": {"grounded": False}}]
    sc = scorecard(vs, [{"latency_s": 1.0}, {"latency_s": 3.0}])
    assert sc["pass_rate"] == 0.5 and sc["dev_pass_rate"] == 1.0 and sc["holdout_pass_rate"] == 0.0
    assert sc["missed_refusals"] == 1
    assert wilson(0.78, 28).endswith("%")


def test_citation_parser_accepts_small_model_formats():
    from forgeai.docs import Chunk
    from forgeai.runtime import AgentRuntime

    labels = {"S1": Chunk("a.pdf#c1", "a.pdf", "x"), "S2": Chunk("b.pdf#c3", "b.pdf", "y")}
    ok, bad = AgentRuntime._parse_citations(["S1 > 5.1", "[S2]", "b.pdf > 3.1", "S9", "nonsense"], labels, 0)
    assert ok == ["S1", "S2"] and bad == ["S9", "nonsense"]
    ok, _ = AgentRuntime._parse_citations(["S1, T1"], labels, 1)
    assert ok == ["S1", "T1"]


def test_numeric_fact_matches_by_value_not_string():
    # regression: a correct calculator answer "$9,910.20" was failed against the fact "9,910.2"
    assert fact_in_text("9,910.2", "The total would be $9,910.20 at the listed unit price.")
    assert fact_in_text("USD 30 per month", "You receive USD 30.00 per month.")
    assert not fact_in_text("9,910.2", "The total would be $9,910.30.")
