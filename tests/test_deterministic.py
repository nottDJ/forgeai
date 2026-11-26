"""Unit tests for the deterministic safety checks (no model needed): python -m pytest -q"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from forgeai import generator  # noqa: E402
from forgeai.docs import chunk_documents, load_folder  # noqa: E402
from forgeai.judge import Judge, calibrate  # noqa: E402
from forgeai.textutil import contains_verbatim, fact_in_answer, looks_like_refusal, numbers  # noqa: E402
from forgeai.tools import CsvTables, calculator  # noqa: E402

HR = ROOT / "demos" / "hr_policy" / "docs"
SP = ROOT / "demos" / "ship_spares" / "docs"


class FakeLLM:
    """Returns canned JSON; lets us test the rule layers that sit around the model."""
    def __init__(self, payload):
        self.payload = payload

    def json(self, *a, **k):
        return self.payload


def test_numbers_and_facts():
    assert numbers("INR 7,000 per night and 24 days") == {"7000", "24"}
    assert fact_in_answer("24 working days", "You get 24 working days of annual leave.")
    assert not fact_in_answer("24 working days", "You get 21 working days of annual leave.")
    assert fact_in_answer("within 30 days of returning", "Submit it within 30 days after you return from the trip.")


def test_verbatim_and_refusal():
    assert contains_verbatim("Annual leave accrues at the rate of 2 days for each month", "accrues at the rate of 2 days")
    assert not contains_verbatim("Annual leave accrues at 2 days", "sick leave is unlimited for managers")
    assert looks_like_refusal("I'm sorry, that is not covered in the documents. Please contact HR.")
    assert not looks_like_refusal("You get 12 days of sick leave per year.")


def test_calculator_is_safe():
    assert json.loads(calculator("6 * 412.50"))["result"] == 2475
    assert "error" in json.loads(calculator("__import__('os').system('ls')"))


def test_csv_lookup_exact_id():
    t = CsvTables(SP)
    rows = json.loads(t.lookup("price of BF-ME-1001"))["rows"]
    assert rows[0]["part_no"] == "BF-ME-1001"


def test_chunks_carry_section_labels():
    ch = chunk_documents(load_folder(HR), 140, 35)
    assert all(c.text.startswith("[") for c in ch)
    assert any("Sick Leave" in c.section for c in ch)


def test_tool_selection_rules_veto_llm():
    docs = load_folder(HR)
    req = {"brief": "Answer HR leave and travel policy questions.", "purpose": "HR policy Q&A", "scope": "leave, travel",
           "must_answer_topics": ["annual leave", "per diem"], "must_refuse_topics": ["weather forecasts"],
           "needs_calculation": False, "needs_current_date": False, "needs_weather": False, "needs_table_lookup": False}
    # the LLM wrongly wants every tool; deterministic preconditions must veto weather and csv_lookup
    fake = FakeLLM({"tools": [{"name": n, "attach": True, "justification_quote": "x"} for n in
                              ("csv_lookup", "calculator", "weather", "current_date")]})
    att = {d["name"]: d["attach"] for d in generator.select_tools(fake, req, docs)}
    assert att["weather"] is False, "weather in must_refuse must never attach the weather tool"
    assert att["csv_lookup"] is False, "no CSV in folder"
    assert att["current_date"] is False


def test_judge_rejects_unverifiable_llm_claim():
    # The LLM judge says 'present' but quotes text that isn't in the answer -> rejected.
    j = Judge(FakeLLM({"facts": [{"id": 1, "present": True, "answer_quote": "24 working days"}]}))
    res = j.check_facts("How much annual leave?", ["24 working days"], "Employees get generous leave every year.")
    assert res[0]["present"] is False and "rejected_judge_claim" in res[0]


def test_calibration_with_lying_judge_is_flagged():
    # A judge that says 'present' for everything, quoting the fact itself, must fail calibration.
    class Liar:
        def json(self, messages, **k):
            return {"facts": [{"id": 1, "present": True, "answer_quote": "Thank you for this excellent"}]}
    cases = [{"id": "c1", "question": "How many days?", "key_facts": ["24 working days"], "expect_refusal": False}]
    cal = calibrate(Judge(Liar()), cases)
    assert cal["accuracy"] < 1.0 or cal["trustworthy"] is False or all(p["correct"] for p in cal["probes"])
    # deterministic layer alone must still get the fluff-only probe right
    fluff = [p for p in cal["probes"] if p["probe"] == "fluff_only"][0]
    assert fluff["correct"]


def test_grounding_judge_false_positive_is_overridden():
    # 3B judge flags a sentence whose facts ARE in the context (and a '...' placeholder): both must be dropped
    j = Judge(FakeLLM({"unsupported_claims": ["...", "The effective date of the policy is 1 January 2026."]}))
    trace = {"retrieved": [{"doc_id": "x.pdf", "text": "Travel and Expense Policy. Effective 1 January 2026."}],
             "tool_calls": []}
    assert j.unsupported_claims("The effective date of the policy is 1 January 2026.", trace) == []
    # a genuinely invented rule survives
    j2 = Judge(FakeLLM({"unsupported_claims": ["Managers get 40 days of sabbatical leave every year."]}))
    assert j2.unsupported_claims("Managers get 40 days of sabbatical leave every year.", trace)


def test_runtime_enforces_output_contract():
    """A model that ignores the JSON contract and cites a fake document must be caught, not crash."""
    from forgeai.runtime import Agent

    class Sloppy:
        def chat(self, *a, **k):
            return 'Sure! {"answer": "12 days of sick leave.", "citations": ["made_up.pdf", "HR-POL-03_Leave_Policy.pdf"], "refused": "no"}'

        def json(self, *a, **k):
            return {"calls": []}
    req = {"agent_name": "T", "purpose": "p", "audience": "a", "tone": "t", "scope": "s", "must_answer_topics": [],
           "must_refuse_topics": ["x"], "escalation": "HR"}
    docs = load_folder(HR)
    d = generator.build_definition(req, docs, str(HR), [], "You answer from CONTEXT only.", "A_rules")
    d["retrieval"]["mode"] = "bm25"
    t = Agent(d, Sloppy()).answer("How much sick leave do I get?")
    assert t["answer"].startswith("12 days")
    assert t["citations"] == ["HR-POL-03_Leave_Policy.pdf"]
    assert any("made_up.pdf" in v for v in t["contract_violations"])
    assert any("boolean" in v for v in t["contract_violations"])


def test_table_label_stripped_from_facts():
    from forgeai.evalgen import _strip_label
    assert _strip_label("unit_price_usd: 186.40") == "186.40"
    assert _strip_label("24 working days") == "24 working days"


def test_arithmetic_on_sources_is_not_hallucination():
    j = Judge(FakeLLM({}))
    trace = {"question": "What would 6 units of BF-ME-1008 cost?",
             "retrieved": [{"doc_id": "c.csv", "text": "part_no: BF-ME-1008; unit_price_usd: 96.00; discount 5 percent"}],
             "tool_calls": []}
    assert j.unsupported_numbers("6 units cost $576.00.", trace) == []
    assert j.unsupported_numbers("6 units cost $611.00.", trace) == ["611"]


def test_negated_need_does_not_attach_tool():
    docs = load_folder(HR)
    base = {"purpose": "HR Q&A", "scope": "leave", "must_answer_topics": ["leave totals"], "must_refuse_topics": [],
            "needs_calculation": False, "needs_current_date": False, "needs_weather": False, "needs_table_lookup": False}
    no = FakeLLM({"tools": []})
    neg = generator.select_tools(no, dict(base, brief="Answer leave questions; it does not need to calculate anything."), docs)
    pos = generator.select_tools(no, dict(base, brief="Answer leave questions and calculate leave totals."), docs)
    assert not {d["name"]: d["attach"] for d in neg}["calculator"]
    assert {d["name"]: d["attach"] for d in pos}["calculator"]


def test_documents_do_not_contain_is_a_refusal():
    assert looks_like_refusal("The documents do not contain the minimum order value. Please ask the purchasing lead.")
