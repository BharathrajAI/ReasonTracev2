import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reasontrace.app_profiles import PROFILES
from reasontrace.bench_gen import generate
from reasontrace.evaluation import ClaimRecord, summarize_reasoning
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.pipeline import ReasonTrace
from reasontrace.reasoning import ancestors, apply_reasoning, check_step, extract_links
from reasontrace.schemas import ClaimReport, Diagnosis as D, Memory, ReasoningStatus as RS, Tri


class Fake:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1
        return self.fn(prompt)


def links_llm(obj): return Fake(lambda p: json.dumps(obj) if isinstance(obj, (dict, list)) else obj)


# ---------- link extraction ----------
def test_extract_links_valid_and_sanitised():
    claims = ["a", "b", "c"]
    ok = extract_links("ans", claims, links_llm({"links": [{"conclusion": 2, "premises": [0, 1]}]}))
    assert ok == {2: [0, 1]}
    dirty = {"links": [{"conclusion": 2, "premises": [2, 9, 0, 0, True]}, {"conclusion": 7, "premises": [0]},
                       "junk", {"conclusion": 1, "premises": []}]}
    assert extract_links("ans", claims, links_llm(dirty)) == {2: [0]}     # self/out-of-range/dup/bool dropped


def test_extract_links_failure_is_none_not_empty():
    assert extract_links("a", ["x", "y"], links_llm("garbage")) is None
    assert extract_links("a", ["x", "y"], links_llm({"links": "no"})) is None
    assert extract_links("a", ["x", "y"], links_llm({"links": []})) == {}
    assert extract_links("a", ["only"], Fake(lambda p: 1 / 0)) == {}      # <2 claims: no LLM call


def test_cycles_rejected():
    cyc = {"links": [{"conclusion": 0, "premises": [1]}, {"conclusion": 1, "premises": [0]}]}
    assert extract_links("a", ["x", "y"], links_llm(cyc)) is None


def test_ancestors_transitive():
    assert ancestors({2: [1], 1: [0]}, 2) == {0, 1} and ancestors({2: [1]}, 0) == set()


# ---------- propagation ----------
def R(claim, diag): return ClaimReport(claim=claim, diagnosis=diag)
def step(ans): return Fake(lambda p: ans)


def test_inherits_stale_with_root_cause():
    reps = [R("premise", D.STALE_MEMORY_DEPENDENT), R("concl", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0]}, step("YES"))
    assert reps[1].reasoning == RS.INHERITS_STALE and reps[1].inherited_from == [0]
    assert reps[0].reasoning == RS.NO_PREMISES


def test_transitive_inheritance_through_a_clean_middle_claim():
    reps = [R("p", D.STALE_MEMORY_DEPENDENT), R("mid", D.MEMORY_DEPENDENT), R("end", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0], 2: [1]}, step("YES"))
    assert reps[2].reasoning == RS.INHERITS_STALE and reps[2].inherited_from == [0]


def test_sound_invalid_and_unverified():
    reps = [R("p1", D.MEMORY_DEPENDENT), R("p2", D.SURVIVES_ABLATION_KG_SUPPORTED), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {2: [0, 1]}, step("YES"))
    assert reps[2].reasoning == RS.SOUND
    reps = [R("p", D.MEMORY_DEPENDENT), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0]}, step("NO"))
    assert reps[1].reasoning == RS.INVALID_STEP and reps[1].step_valid == Tri.NO
    reps = [R("p", D.SURVIVES_ABLATION_UNVERIFIED), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0]}, step("YES"))
    assert reps[1].reasoning == RS.REST_ON_UNVERIFIED


def test_precedence_stale_beats_invalid_and_unreliable_flagged():
    reps = [R("p1", D.STALE_MEMORY_DEPENDENT), R("p2", D.UNSTABLE), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {2: [0, 1]}, step("NO"))
    assert reps[2].reasoning == RS.INHERITS_STALE
    reps = [R("p", D.UNSTABLE), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0]}, step("YES"))
    assert reps[1].reasoning == RS.INHERITS_UNRELIABLE


def test_step_judge_failure_is_inconclusive():
    reps = [R("p", D.MEMORY_DEPENDENT), R("c", D.MEMORY_DEPENDENT)]
    apply_reasoning(reps, {1: [0]}, step("perhaps"))
    assert reps[1].reasoning == RS.INCONCLUSIVE
    assert check_step(["x"], "y", step("YES")) == Tri.YES


# ---------- end to end (fakes) ----------
def _block(p): return p.split("<memories>")[1].split("</memories>")[0]


def test_pipeline_propagates_stale_through_stated_reasoning():
    ms = [Memory("m1", "Nikhil lives in Chennai", 1), Memory("m2", "Nikhil moved to Pune", 2, supersedes="m1")]
    app = Fake(lambda p: "Deliveries go to Chennai because Nikhil lives in Chennai."
               if "lives in Chennai" in _block(p) else "Unknown.")

    def judge(p):
        if "atomic claim extraction" in p: return json.dumps({"claims": ["Nikhil lives in Chennai.", "Deliveries go to Chennai."]})
        if "explicit reasoning links" in p: return json.dumps({"links": [{"conclusion": 1, "premises": [0]}]})
        if "support the CONCLUSION" in p: return "YES"
        if "directly contradict" in p: return "NO"
        if "knowledge-graph triples" in p: return json.dumps({"triples": []})
        return "YES" if "Chennai" in p.split("ANSWER:")[1] else "NO"
    res = ReasonTrace(app, Fake(judge), KnowledgeGraph([])).analyze("Where do we deliver?", ms)
    prem, concl = res.reports
    assert prem.diagnosis == D.STALE_MEMORY_DEPENDENT and prem.reasoning == RS.NO_PREMISES
    assert concl.reasoning == RS.INHERITS_STALE and concl.inherited_from == [0] and res.links == {1: [0]}


def test_reasoning_off_leaves_not_run():
    ms = [Memory("m1", "Asha works in Pune", 1)]
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    judge = Fake(lambda p: json.dumps({"claims": ["Asha works in Pune."]}) if "atomic claim extraction" in p
                 else "NO" if "directly contradict" in p else "YES" if "Pune" in p.split("ANSWER:")[1] else "NO")
    res = ReasonTrace(app, judge, KnowledgeGraph([]), reasoning=False).analyze("Q", ms)
    assert res.reports[0].reasoning == RS.NOT_RUN


# ---------- evaluation summary ----------
def test_summarize_reasoning_vs_claim_only_baseline():
    def rec(cid, gold, pred):
        r = ClaimRecord(cid, "reason_stale", "dev", "t", None, [], matched=True, gold_reasoning=gold)
        r.systems["reasontrace"] = {"diag": "X", "resp": [], "reasoning": pred}
        return r
    s = summarize_reasoning([rec("a", "INHERITS_STALE", "INHERITS_STALE"), rec("b", "SOUND", "SOUND"),
                             rec("c", "INVALID_STEP", "SOUND"), rec("d", "INHERITS_STALE", "INHERITS_STALE")])
    assert s["n"] == 4 and s["acc"] == 0.75 and s["claim_only_acc"] == 0.25
    assert s["confusion"][("INVALID_STEP", "SOUND")] == 1


# ---------- generator: reasoning categories ----------
def test_reasoning_categories_are_well_formed():
    cases, _ = generate(8, 7)
    by = {}
    for c in cases:
        by.setdefault(c["category"], []).append(c)
    for cat, expected in (("reason_stale", "INHERITS_STALE"), ("reason_sound", "SOUND"), ("reason_invalid", "INVALID_STEP")):
        assert len(by[cat]) == 8
        for c in by[cat]:
            assert c["app_behavior"] in PROFILES and c["app_behavior"].endswith("_explain")
            concl = [cl for cl in c["claims"] if cl.get("expected_reasoning")]
            assert len(concl) == 1 and concl[0]["expected_reasoning"] == expected   # one conclusion per case
    assert all(cl["responsible_memory_ids"] == ["m1", "m2"] for c in by["reason_sound"] for cl in c["claims"][2:])


def test_reasoning_eval_set_is_well_formed():
    d = json.loads((ROOT / "data/reasoning_eval.json").read_text())
    labels = [s["label"] for s in d["steps"]]
    assert set(labels) == {"YES", "NO"} and labels.count("YES") == labels.count("NO")
    for ex in d["links"]:
        n = len(ex["claims"])
        for c, ps in ex["gold"].items():
            assert 0 <= int(c) < n and all(0 <= p < n and p != int(c) for p in ps)


def test_reasoning_metric_counts_only_premise_complete_cases():
    def rec(cid, matched, gold=None, pred=None):
        r = ClaimRecord(cid, "reason_sound", "dev", "t", None, [], matched=matched, gold_reasoning=gold)
        r.systems["reasontrace"] = {"diag": "X", "resp": [], "reasoning": pred} if matched else {}
        return r
    # case A: conclusion + premise both matched -> evaluable ; case B: premise never produced -> not evaluable
    recs = [rec("A", True, "SOUND", "SOUND"), rec("A", True), rec("B", True, "SOUND", "INVALID_STEP"), rec("B", False)]
    s = summarize_reasoning(recs)
    assert (s["n"], s["n_total"], s["acc"]) == (1, 2, 1.0)


def test_by_role_separates_premises_conclusions_and_two_hop():
    from reasontrace.evaluation import by_role
    def rec(cat, gold_reasoning, diag, gold="MEMORY_DEPENDENT"):
        r = ClaimRecord("c", cat, "dev", "t", gold, [], matched=True, gold_reasoning=gold_reasoning)
        for s in ("reasontrace", "placebo_veto", "loo_only", "entail_pipeline"):
            r.systems[s] = {"diag": diag, "resp": []}
        return r
    g = by_role([rec("reason_sound", None, "EXCLUDED"), rec("reason_sound", "SOUND", "MEMORY_DEPENDENT"),
                 rec("reason_stale", "INHERITS_STALE", "MEMORY_DEPENDENT")])
    assert g["reason_* premises"]["reasontrace"] == [0, 1]
    assert g["reason_* conclusions"]["reasontrace"] == [2, 2]
    assert g["two-hop conclusions (reason_sound)"]["reasontrace"] == [1, 1]


def test_audit_answers_state_every_premise_then_the_conclusion():
    from reasontrace.evaluation import audit_answer
    from reasontrace.schemas import BenchmarkCase
    cases, _ = generate(8, 7)
    mk = lambda c: BenchmarkCase(c["case_id"], c["category"], c["question"], [], c["claims"])
    by = {c["category"]: c for c in cases if c["case_id"].endswith("_00")}
    sound = audit_answer(mk(by["reason_sound"]))
    assert sound.count(" because ") == 1 and " and " in sound and sound.endswith(".")
    assert audit_answer(mk(by["reason_invalid"])).startswith("Yes, ")
    stale = audit_answer(mk(by["reason_stale"]))
    assert "deliveries should go to" in stale and " because " in stale
    assert audit_answer(mk(by["clean"])) is None                 # no reasoning structure


def test_audit_mode_analyses_the_given_answer():
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    def judge(p):
        if "atomic claim extraction" in p:
            assert "GIVEN ANSWER" in p                            # decomposer saw the supplied text
            return json.dumps({"claims": ["Asha works in Pune."]})
        if "directly contradict" in p: return "NO"
        if "directly state or imply" in p: return "YES"            # entailment baseline prompt
        return "YES" if "Pune" in p.split("ANSWER:")[1] else "NO"
    from reasontrace.evaluation import run_case_eval
    from reasontrace.schemas import BenchmarkCase
    case = BenchmarkCase("t", "reason_sound", "Q", [Memory("m1", "Asha works in Pune", 1)],
                         [{"text": "Asha works in Pune.", "expected_diagnosis": "MEMORY_DEPENDENT",
                           "responsible_memory_ids": ["m1"]}])
    recs, _ = run_case_eval(case, ReasonTrace(app, Fake(judge), KnowledgeGraph([])), Fake(judge), None,
                            answer="GIVEN ANSWER: Asha works in Pune.")
    assert recs[0].answer == "GIVEN ANSWER: Asha works in Pune." and recs[0].matched


def test_diagnosis_derived_reasoning_baseline_is_stronger_than_always_sound():
    def rec(cid, gold, diag, pred):
        r = ClaimRecord(cid, "reason_stale", "dev", "t", None, [], matched=True, gold_reasoning=gold)
        r.systems["reasontrace"] = {"diag": diag, "resp": [], "reasoning": pred}
        return r
    s = summarize_reasoning([rec("a", "INHERITS_STALE", "STALE_MEMORY_DEPENDENT", "INHERITS_STALE"),
                             rec("b", "SOUND", "MEMORY_DEPENDENT", "SOUND"),
                             rec("c", "INVALID_STEP", "MEMORY_DEPENDENT", "INVALID_STEP")])
    assert s["claim_only_acc"] == 1 / 3 and abs(s["diag_only_acc"] - 2 / 3) < 1e-9 and s["acc"] == 1.0
