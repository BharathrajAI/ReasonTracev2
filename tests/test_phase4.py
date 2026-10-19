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
            assert set(cl["responsible_memory_ids"]) <= ids
            assert c["app_behavior"] in PROFILES
        assert not FORBIDDEN & set(re.findall(r"[A-Z][a-z]+", " ".join(m["text"] for m in c["memories"])))
        if c["category"] == "parametric":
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
    assert len(cases) == 56 and (ROOT / "data/kg/bench_kg.json").exists()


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


def test_no_placebo_variant_ignores_unstable_flag():
    r = ClaimReport(claim="c", survives_full_ablation=Tri.NO, placebo_survives=Tri.NO, grounded=Tri.YES,
                    effects=[MemoryEffect("m1", Tri.YES, Tri.YES)])
    assert reclassify(r, [Memory("m1", "x")], "reasontrace").diagnosis == Diagnosis.UNSTABLE
    assert reclassify(r, [Memory("m1", "x")], "no_placebo").diagnosis == Diagnosis.MEMORY_DEPENDENT


def test_reclassify_leaves_excluded_claims_alone():
    r = ClaimReport(claim="he lives there", diagnosis=Diagnosis.EXCLUDED, exclusion_reason="pronoun")
    assert reclassify(r, [], "no_placebo").diagnosis == Diagnosis.EXCLUDED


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
