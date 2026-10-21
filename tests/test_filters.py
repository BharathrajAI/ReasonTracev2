from reasontrace.claims.filters import exclusion_reason
from reasontrace.pipeline import ReasonTrace
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.schemas import Diagnosis, Memory
import json


def test_exclusions():
    assert exclusion_reason("Bharath currently lives in Bangalore.") == ""
    assert exclusion_reason("Asha works in Pune") == ""
    assert "pronoun" in exclusion_reason("It's likely that he currently lives there.")
    assert "first-person" in exclusion_reason("I don't have any information about his location.")
    assert exclusion_reason("Chennai is the oldest recorded memory.")
    assert exclusion_reason("This is just an educated guess based on past data.")


class Fake:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1
        return self.fn(prompt)


def test_excluded_claim_is_not_attributed_and_costs_no_judge_calls():
    app = Fake(lambda p: "Bharath moved to Bangalore, so he lives there.")
    def judge_fn(p):
        if "atomic claim extraction" in p:
            return json.dumps({"claims": ["he currently lives there"]})
        raise AssertionError("judge must not be called for an excluded claim")
    judge = Fake(judge_fn)
    res = ReasonTrace(app, judge, KnowledgeGraph([])).analyze("Q", [Memory("m1", "x")])
    r = res.reports[0]
    assert r.diagnosis == Diagnosis.EXCLUDED and r.effects == [] and r.exclusion_reason


def test_exact_claims_from_real_run():
    ok = ["It's likely that Bharath currently lives in Bangalore",
          "Priya likely eats chicken",
          "Chicken is probably a staple in Priya's diet",
          "Many people in modern societies consume chicken as a common protein source",
          "Python has simplicity, flexibility, and extensive libraries such as TensorFlow and Keras",
          "Bharath moved to Bangalore"]
    for c in ok:
        assert exclusion_reason(c) == "", c
    bad = {"There is no information about Bharath's current living situation": "memory system",
           "This is an educated guess based on past data": "memory system",
           "Chennai is the oldest recorded memory": "memory system",
           "Bharath, one of our users, has a particular interest in Python": "first-person",
           "He currently lives there": "pronoun",
           "It's likely that he currently lives there": "pronoun",
           "It is used for data science": "pronoun"}
    for c, kind in bad.items():
        assert kind in exclusion_reason(c), (c, exclusion_reason(c))


def test_possessive_tolerated_only_after_a_name():
    ok = ["It's likely that Manish drinks milk daily as part of his regular diet",
          "Manish drinks milk as part of his diet"]
    for c in ok:
        assert exclusion_reason(c) == "", c
    for c in ["His diet includes milk", "Her badge is registered to the Pune office",
              "The oldest memory indicates that she lives in Mysuru", "The oldest memory shows his city is Pune"]:
        assert "pronoun" in exclusion_reason(c), c


def test_claims_that_v040_wrongly_excluded_in_reasoning_cases():
    for c in ["Kovix has its office in Coimbatore", "Pixelforge has its office in Lucknow",
              "Indore is the city listed as her residence in the oldest memory",
              "Ahmedabad is the city listed as his residence in the oldest memory"]:
        assert exclusion_reason(c) == "", c
