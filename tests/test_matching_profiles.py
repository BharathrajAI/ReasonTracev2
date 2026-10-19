from reasontrace.matching import best_match
from reasontrace.app_profiles import PROFILES, prefer_oldest
from reasontrace.schemas import Memory
from reasontrace.benchmark import load_all
from reasontrace.config import ROOT

def test_best_match():
    prod = ["Bharath moved to Bangalore.", "Bharath currently lives in Bangalore."]
    assert best_match("Bharath currently lives in Bangalore.", prod) == 1
    assert best_match("Totally unrelated sentence here", prod) is None

def test_prefer_oldest_orders_and_instructs():
    ms = [Memory("m2", "new", 2), Memory("m1", "old", 1)]
    p = prefer_oldest("Q?", ms)
    assert p.index("- old") < p.index("- new") and "FIRST" in p

def test_all_cases_load_with_valid_profiles():
    cases = load_all(ROOT / "data/benchmark/cases")
    assert len(cases) >= 6
    assert all(c.app_behavior in PROFILES for c in cases)


def test_match_claim_uses_judge():
    from reasontrace.matching import match_claim
    class J:
        calls = 0
        def ask(self, p, **k): return "YES" if "Android" in p.split("ANSWER:")[1] else "NO"
    prod = ["Java is a popular language.", "Java is used for developing Android apps."]
    assert match_claim("Java is commonly used for Android development.", prod, J()) == 1
    assert match_claim("Java is used for games.", ["Java is a popular language."], J()) is None
