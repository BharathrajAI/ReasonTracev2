from reasontrace.intervention.engine import run_interventions, analyze_claim, memory_views
from reasontrace.schemas import Memory, Tri
from reasontrace.claims.decomposer import decompose
from reasontrace.llm.parsing import ParseError
import pytest


class Fake:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1
        return self.fn(prompt)


def mem_block(p):  # text between <memories> tags
    return p.split("<memories>")[1].split("</memories>")[0]

def judge_fn(keyword):
    return lambda p: "YES" if keyword in p.split("ANSWER:")[1] else "NO"


def test_view_count():
    ms = [Memory("a", "x"), Memory("b", "y")]
    assert len(memory_views(ms, placebo=False)) == 2 + 2 * 2   # full, none, 2 drops, 2 onlys
    assert len(memory_views(ms)) == 2 + 2 * 2 + 1              # + placebo
    assert len(memory_views(ms, sufficiency=False, placebo=False)) == 2 + 2


def test_single_necessary_memory():
    ms = [Memory("m1", "Bharath lives in Chennai"),
          Memory("m2", "Bharath moved to Bangalore"),
          Memory("m3", "Bharath likes Python")]
    app = Fake(lambda p: "Bharath lives in Bangalore." if "moved to Bangalore" in mem_block(p)
               else "I don't know.")
    answers = run_interventions("Where does Bharath live?", ms, app)
    rep = analyze_claim("Bharath lives in Bangalore.", answers, ms, Fake(judge_fn("Bangalore")))
    eff = {e.memory_id: e for e in rep.effects}
    assert eff["m2"].necessary == Tri.YES and eff["m2"].sufficient == Tri.YES
    assert eff["m1"].necessary == Tri.NO and eff["m1"].sufficient == Tri.NO
    assert rep.survives_full_ablation == Tri.NO


def test_redundant_support_caught_by_sufficiency():
    ms = [Memory("m1", "Asha works at the Pune office"),
          Memory("m2", "Asha's badge is registered to Pune")]
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in mem_block(p) else "Unknown.")
    answers = run_interventions("Where does Asha work?", ms, app)
    rep = analyze_claim("Asha works in Pune.", answers, ms, Fake(judge_fn("Pune")))
    for e in rep.effects:
        assert e.necessary == Tri.NO        # leave-one-out misses both...
        assert e.sufficient == Tri.YES      # ...sufficiency recovers them
    assert rep.survives_full_ablation == Tri.NO   # claim is still memory-dependent


def test_parametric_claim_not_sufficient():
    ms = [Memory("m1", "Bharath likes Python")]
    app = Fake(lambda p: "Python is used for data science.")
    answers = run_interventions("Q", ms, app)
    rep = analyze_claim("Python is used for data science.", answers, ms,
                        Fake(judge_fn("data science")))
    assert rep.survives_full_ablation == Tri.YES
    assert rep.effects[0].sufficient == Tri.NO     # survives with no memory => not memory-produced


def test_unknown_judge_output_propagates():
    ms = [Memory("m1", "x")]
    app = Fake(lambda p: "answer")
    answers = run_interventions("Q", ms, app)
    rep = analyze_claim("c", answers, ms, Fake(lambda p: "perhaps"))
    assert rep.survives_full_ablation == Tri.UNKNOWN
    assert rep.effects[0].necessary == Tri.UNKNOWN


def test_decompose_retry_and_failure():
    good = Fake(lambda p: '```json\n{"claims": ["A", "B"]}\n```')
    assert decompose("x", good) == ["A", "B"]
    with pytest.raises(ParseError):
        decompose("x", Fake(lambda p: "garbage"))
