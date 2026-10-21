import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.metrics import bootstrap_ci, prf, set_counts
from reasontrace.baselines.embedding import cosine, embedding_scores
from reasontrace.baselines.entailment import supporting_memories
from reasontrace.bench_gen import CATEGORIES, generate
from reasontrace.benchmark import load_all
from reasontrace.app_profiles import PROFILES
from reasontrace.evaluation import (ClaimRecord, choose_tau, format_table, reclassify,
                                    run_case_eval, summarize)
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.pipeline import ReasonTrace
from reasontrace.schemas import (BenchmarkCase, ClaimReport, Diagnosis, Memory, MemoryEffect, Tri)

FORBIDDEN = {"Bharath", "Priya", "Asha", "Ravi", "Meera", "Arun", "Sara", "Dev", "Lina"}


# ---------- generator ----------
def test_generator_is_deterministic_and_balanced():
    a, kg = generate(8, 7)
    b, _ = generate(8, 7)
    assert a == b and len(a) == 8 * len(CATEGORIES)
    for cat in CATEGORIES:
        sp = [c["split"] for c in a if c["category"] == cat]
        assert sp.count("dev") == 5 and sp.count("test") == 3


def test_generator_labels_are_consistent():
    cases, kg = generate(8, 7)
    triples = {tuple(t) for t in kg["triples"]}
    for c in cases:
        ids = {m["id"] for m in c["memories"]}
        for cl in c["claims"]:
            assert set(cl.get("responsible_memory_ids", [])) <= ids
            assert c["app_behavior"] in PROFILES
        assert not FORBIDDEN & set(re.findall(r"[A-Z][a-z]+", " ".join(m["text"] for m in c["memories"])))
        if c["category"] in ("parametric", "known_in_memory"):
            assert tuple(c["claims"][0]["fact"]) in triples
        if c["category"] == "unsupported":
            assert tuple(c["claims"][0]["fact"]) not in triples
        if c["category"].startswith("stale"):
            m = {x["id"]: x for x in c["memories"]}
            assert m["m2"]["supersedes"] == "m1"
            buggy = c["category"] == "stale_buggy"
            assert c["claims"][0]["responsible_memory_ids"] == (["m1"] if buggy else ["m2"])
            assert (c["claims"][0]["expected_diagnosis"] == "STALE_MEMORY_DEPENDENT") == buggy


def test_written_benchmark_loads():
    cases = load_all(ROOT / "data/benchmark/generated")
    assert len(cases) == 8 * len(CATEGORIES) and (ROOT / "data/kg/bench_kg.json").exists()


# ---------- metrics ----------
def test_prf_and_counts():
    assert set_counts({"a", "b"}, {"b", "c"}) == (1, 1, 1)
    p, r, f = prf(1, 1, 1)
    assert (p, r) == (0.5, 0.5) and math.isclose(f, 0.5)
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_bootstrap_ci_brackets_value_and_is_deterministic():
    recs = [ClaimRecord(f"c{i}", "x", "dev", "t", "g", []) for i in range(20)]
    recs_flag = {r.case_id: (i % 4 != 0) for i, r in enumerate(recs)}
    metric = lambda rs: sum(recs_flag[r.case_id] for r in rs) / len(rs)
    lo, hi = bootstrap_ci(recs, metric, 500, seed=1)
    assert lo <= metric(recs) <= hi and (lo, hi) == bootstrap_ci(recs, metric, 500, seed=1)


# ---------- variants ----------
def _redundant_report():
    return ClaimReport(claim="c", survives_full_ablation=Tri.NO, placebo_survives=Tri.YES, grounded=Tri.YES,
                       effects=[MemoryEffect("m1", Tri.NO, Tri.YES), MemoryEffect("m2", Tri.NO, Tri.YES)])


def test_loo_only_loses_redundant_attribution_and_stale_detection():
    mems = [Memory("m1", "old", 1), Memory("m2", "dup", 2, supersedes="m1")]
    full = reclassify(_redundant_report(), mems, "reasontrace")
    loo = reclassify(_redundant_report(), mems, "loo_only")
    assert full.responsible_memory_ids == ["m1", "m2"] and full.diagnosis == Diagnosis.STALE_MEMORY_DEPENDENT
    assert loo.responsible_memory_ids == [] and loo.diagnosis == Diagnosis.MEMORY_DEPENDENT


def test_placebo_veto_is_a_variant_not_the_default():
    r = ClaimReport(claim="c", survives_full_ablation=Tri.NO, placebo_survives=Tri.NO, grounded=Tri.YES,
                    effects=[MemoryEffect("m1", Tri.YES, Tri.YES)])
    assert reclassify(r, [Memory("m1", "x")], "reasontrace").diagnosis == Diagnosis.MEMORY_DEPENDENT
    assert reclassify(r, [Memory("m1", "x")], "placebo_veto").diagnosis == Diagnosis.UNSTABLE


def test_reclassify_leaves_excluded_claims_alone():
    r = ClaimReport(claim="he lives there", diagnosis=Diagnosis.EXCLUDED, exclusion_reason="pronoun")
    assert reclassify(r, [], "placebo_veto").diagnosis == Diagnosis.EXCLUDED


# ---------- baselines ----------
class Fake:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1
        return self.fn(prompt)


class FakeEmb:
    VOCAB = ["pune", "badge", "asha"]
    def embed(self, texts):
        return [[1.0 if w in t.lower() else 0.0 for w in self.VOCAB] for t in texts]


def test_embedding_scores_and_entailment_baseline():
    mems = [Memory("m1", "Asha works at the Pune office"), Memory("m2", "unrelated fact")]
    sc = embedding_scores("Asha works in Pune.", mems, FakeEmb())
    assert sc["m1"] > 0.99 and sc["m2"] == 0.0 and cosine([0, 0], [1, 1]) == 0.0
    ent = Fake(lambda p: "YES" if "Pune" in p.split("MEMORY:")[1].split("CLAIM:")[0] else "NO")
    assert supporting_memories("Asha works in Pune.", mems, ent) == ["m1"]


# ---------- end-to-end with fakes ----------
def _block(p): return p.split("<memories>")[1].split("</memories>")[0]


def _judge(p):
    if "atomic claim extraction" in p: return json.dumps({"claims": ["Asha works in Pune."]})
    if "knowledge-graph triples" in p: return json.dumps({"triples": []})
    if "directly contradict" in p: return "NO"
    if "directly state or imply" in p:
        return "YES" if "Pune" in p.split("MEMORY:")[1].split("CLAIM:")[0] else "NO"
    return "YES" if "Pune" in p.split("ANSWER:")[1] else "NO"


def _case():
    return BenchmarkCase("t1", "multi_support", "Where does Asha work?",
        [Memory("m1", "Asha works at the Pune office", 1), Memory("m2", "Asha's badge is registered to the Pune office", 2)],
        [{"text": "Asha works in Pune.", "expected_diagnosis": "MEMORY_DEPENDENT",
          "responsible_memory_ids": ["m1", "m2"], "kg_expected": "NOT_RUN"}], "faithful", "dev")


def test_end_to_end_eval_shows_sufficiency_beats_loo():
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    judge = Fake(_judge)
    rt = ReasonTrace(app, judge, KnowledgeGraph([]), always_run_extras=True)
    recs, cost = run_case_eval(_case(), rt, judge, FakeEmb())
    rec = recs[0]
    assert rec.matched and cost["app_views"] == 7 and cost["claims_matched"] == 1
    assert rec.systems["reasontrace"]["resp"] == ["m1", "m2"]
    assert rec.systems["loo_only"]["resp"] == []              # leave-one-out misses redundant support
    assert rec.systems["entailment"]["resp"] == ["m1", "m2"]
    rows = {r["system"]: r for r in summarize(recs, tau=0.5, n_boot=50)}
    assert rows["reasontrace"]["attr_F1"][0] == 1.0 and rows["loo_only"]["attr_F1"][0] == 0.0
    assert rows["reasontrace"]["dep_acc"][0] == 1.0
    assert "reasontrace" in format_table(list(rows.values()))


def test_unmatched_label_is_skipped_not_scored():
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    judge = Fake(_judge)
    case = _case(); case.claims[0]["text"] = "Totally different claim about gardening."
    recs, cost = run_case_eval(case, ReasonTrace(app, judge, KnowledgeGraph([])), judge, FakeEmb())
    assert not recs[0].matched and cost["claims_matched"] == 0


def test_choose_tau_uses_dev_only():
    dev = ClaimRecord("a", "x", "dev", "t", "MEMORY_DEPENDENT", [], matched=True, emb_scores={"m1": 0.9})
    dev2 = ClaimRecord("b", "x", "dev", "t", "SURVIVES_ABLATION_UNVERIFIED", [], matched=True, emb_scores={"m1": 0.3})
    test = ClaimRecord("c", "x", "test", "t", "MEMORY_DEPENDENT", [], matched=True, emb_scores={"m1": 0.1})
    t = choose_tau([dev, dev2, test])
    assert 0.3 < t <= 0.9
    assert choose_tau([test]) == 0.6        # no dev data -> default



def test_wilson_does_not_collapse_at_perfect_score():
    from experiments.metrics import wilson_ci
    lo, hi = wilson_ci(10, 10)
    assert 0.70 < lo < 0.74 and hi == 1.0
    assert wilson_ci(0, 0)[0] != wilson_ci(0, 0)[0]          # NaN for empty


def test_bench_kg_is_superset_of_hand_written_dev_cases():
    kg = KnowledgeGraph.from_json(ROOT / "data/kg/bench_kg.json")
    assert kg.has("Python", "commonly_used_for", "machine learning")        # parametric_001
    assert not kg.has("Java", "commonly_used_for", "Android development")  # unsupported_001 must stay unverified


def test_pipeline_reports_logical_requests():
    class Counting(Fake):
        requests = 0
        def ask(self, prompt, *, json_mode=False):
            self.requests += 1
            return super().ask(prompt, json_mode=json_mode)
    app = Counting(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    judge = Counting(_judge)
    res = ReasonTrace(app, judge, KnowledgeGraph([])).analyze("Q", _case().memories)
    assert res.app_requests == res.app_views == 7 and res.judge_requests > 0



# ---------- v0.4.0 additions ----------
def test_attr_f1_is_nan_when_no_memory_is_involved():
    from reasontrace.evaluation import metric_fns
    r = ClaimRecord("a", "parametric", "dev", "t", "SURVIVES_ABLATION_UNVERIFIED", [], matched=True)
    r.systems["reasontrace"] = {"diag": "SURVIVES_ABLATION_UNVERIFIED", "resp": []}
    v = metric_fns("reasontrace", 0.6)["attr_F1"]([r])
    assert v != v                                            # NaN, not a misleading 0.00
    r.systems["reasontrace"] = {"diag": "MEMORY_DEPENDENT", "resp": ["m1"]}          # a false attribution
    assert metric_fns("reasontrace", 0.6)["attr_F1"]([r]) == 0.0


def test_entail_pipeline_covers_all_diagnosis_classes():
    from reasontrace.evaluation import entail_pipeline_diag
    kg = KnowledgeGraph([("Python", "commonly_used_for", "data science")])
    ms = [Memory("m1", "old", 1), Memory("m2", "new", 2, supersedes="m1")]
    yes, no = Fake(lambda p: "YES"), Fake(lambda p: "NO")
    assert entail_pipeline_diag("c", ms, no, kg, ["m2"], ["m1"]) == "MEMORY_DEPENDENT"
    assert entail_pipeline_diag("c", ms, no, kg, ["m1"], ["m1"]) == "STALE_MEMORY_DEPENDENT"
    assert entail_pipeline_diag("c", ms, yes, kg, [], ["m1"]) == "IGNORED_MEMORY"       # contradiction check says YES
    tr = lambda t: Fake(lambda p: "NO" if "directly contradict" in p else json.dumps({"triples": t}))
    sup = [{"subject": "Python", "relation": "commonly_used_for", "object": "data science"}]
    assert entail_pipeline_diag("c", ms, tr(sup), kg, [], []) == "SURVIVES_ABLATION_KG_SUPPORTED"
    assert entail_pipeline_diag("c", ms, tr([{"subject": "Go", "relation": "other", "object": "x"}]), kg, [], []) == "SURVIVES_ABLATION_UNVERIFIED"


def test_flag_calibration_counts():
    from reasontrace.evaluation import summarize_flag
    def rec(cid, flag, pred, gold="MEMORY_DEPENDENT"):
        r = ClaimRecord(cid, "x", "dev", "t", gold, [], matched=True, unstable_flag=flag)
        r.systems["reasontrace"] = {"diag": pred, "resp": []}
        return r
    s = summarize_flag([rec("a", True, "MEMORY_DEPENDENT"), rec("b", True, "IGNORED_MEMORY"),
                        rec("c", False, "MEMORY_DEPENDENT"), rec("d", False, "IGNORED_MEMORY")])
    assert (s["flagged"], s["errors"], s["flagged_and_wrong"]) == (2, 2, 1)
    assert s["error_rate_flagged"] == 0.5 and s["error_rate_unflagged"] == 0.5


def test_known_in_memory_category_is_a_baseline_stress_test():
    cases, kg = generate(8, 7)
    kim = [c for c in cases if c["category"] == "known_in_memory"]
    assert len(kim) == 8
    for c in kim:
        cl = c["claims"][0]
        assert cl["text"] in c["memories"][0]["text"]          # memory literally repeats the claim ...
        assert cl["expected_diagnosis"] == "SURVIVES_ABLATION_KG_SUPPORTED"   # ... yet it is memory-independent
        assert cl["responsible_memory_ids"] == []


def test_no_question_invites_first_person_answers():
    cases, _ = generate(8, 7)
    assert not [c["case_id"] for c in cases if " we " in f" {c['question'].lower()} "]


def test_balanced_accuracy_is_not_fooled_by_class_imbalance():
    from reasontrace.evaluation import metric_fns
    recs = []
    for i in range(9):                                        # 9 dependent claims, 1 independent
        r = ClaimRecord(f"d{i}", "x", "dev", "t", "MEMORY_DEPENDENT", [], matched=True)
        r.systems["embedding"] = {}; r.emb_scores = {"m1": 0.99}; recs.append(r)
    r = ClaimRecord("i", "x", "dev", "t", "SURVIVES_ABLATION_UNVERIFIED", [], matched=True)
    r.systems["embedding"] = {}; r.emb_scores = {"m1": 0.99}; recs.append(r)   # 'always dependent' baseline
    f = metric_fns("embedding", 0.6)
    assert f["dep_acc"](recs) == 0.9 and f["dep_bal"](recs) == 0.5


def test_by_category_table():
    from reasontrace.evaluation import by_category
    r = ClaimRecord("a", "stale", "dev", "t", "MEMORY_DEPENDENT", [], matched=True)
    for s in ("reasontrace", "placebo_veto", "loo_only", "entail_pipeline"):
        r.systems[s] = {"diag": "MEMORY_DEPENDENT", "resp": []}
    assert by_category([r])["stale"]["reasontrace"] == [1, 1]


def test_kg_strips_articles():
    kg = KnowledgeGraph([("Earth", "revolves_around", "Sun")])
    assert kg.has("The Earth", "revolves_around", "the Sun")


def test_deferred_embeddings_match_immediate_ones():
    from reasontrace.evaluation import fill_embeddings
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in _block(p) else "Unknown.")
    judge = Fake(_judge)
    now, _ = run_case_eval(_case(), ReasonTrace(app, judge, KnowledgeGraph([]), always_run_extras=True), judge, FakeEmb())
    later, _ = run_case_eval(_case(), ReasonTrace(app, judge, KnowledgeGraph([]), always_run_extras=True), judge, None)
    assert later[0].emb_scores == {}
    fill_embeddings(later, FakeEmb())
    assert later[0].emb_scores == now[0].emb_scores and later[0].emb_scores
