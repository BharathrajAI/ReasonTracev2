import json
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.pipeline import ReasonTrace
from reasontrace.schemas import Diagnosis, KGStatus, Memory

KG = KnowledgeGraph(
    [("Python", "commonly_used_for", "Data Science"), ("Earth", "revolves_around", "Sun")],
    functional_relations=["revolves_around"])


class Fake:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1
        return self.fn(prompt)

def block(p): return p.split("<memories>")[1].split("</memories>")[0]


def make_judge(claims, triples=None, contradict=lambda p: "NO", survive_kw=None):
    """Routes by prompt type so one fake serves decomposer, judge, KG, contradiction."""
    def fn(p):
        if "atomic claim extraction" in p:
            return json.dumps({"claims": claims})
        if "knowledge-graph triples" in p:
            return json.dumps({"triples": triples or []})
        if "directly contradict" in p:
            return contradict(p)
        return "YES" if survive_kw in p.split("ANSWER:")[1] else "NO"
    return Fake(fn)


def test_kg_verdicts():
    assert KG.verify_triples([("python", "commonly used for", "data science")]) == KGStatus.SUPPORTED
    assert KG.verify_triples([("Earth", "revolves_around", "Moon")]) == KGStatus.CONTRADICTED
    assert KG.verify_triples([("Java", "used_for", "Android")]) == KGStatus.UNVERIFIED
    assert KG.verify_triples([]) == KGStatus.UNVERIFIED   # nothing checkable != error


def test_kg_extraction_failure_is_not_run():
    assert KG.verify_claim("x", Fake(lambda p: "garbage")) == KGStatus.NOT_RUN


def test_stale_memory_diagnosed():
    ms = [Memory("m1", "Bharath lives in Chennai", 1),
          Memory("m2", "Bharath moved to Bangalore", 2, supersedes="m1")]
    # buggy app: keeps answering from the OLD memory when it is present
    app = Fake(lambda p: "Bharath lives in Chennai." if "lives in Chennai" in block(p) else "Unknown.")
    judge = make_judge(["Bharath lives in Chennai."], survive_kw="Chennai")
    res = ReasonTrace(app, judge, KG).analyze("Where does Bharath live?", ms)
    r = res.reports[0]
    assert r.diagnosis == Diagnosis.STALE_MEMORY_DEPENDENT
    assert r.responsible_memory_ids == ["m1"]


def test_fresh_memory_is_plain_dependent():
    ms = [Memory("m1", "Bharath lives in Chennai", 1),
          Memory("m2", "Bharath moved to Bangalore", 2, supersedes="m1")]
    app = Fake(lambda p: "Bharath lives in Bangalore." if "moved to Bangalore" in block(p) else "Unknown.")
    judge = make_judge(["Bharath lives in Bangalore."], survive_kw="Bangalore")
    r = ReasonTrace(app, judge, KG).analyze("Where?", ms).reports[0]
    assert r.diagnosis == Diagnosis.MEMORY_DEPENDENT and r.responsible_memory_ids == ["m2"]


def test_parametric_claim_goes_to_kg():
    ms = [Memory("m1", "Bharath likes Python")]
    app = Fake(lambda p: "Python is commonly used for data science.")
    judge = make_judge(["Python is commonly used for data science."],
                       triples=[{"subject": "Python", "relation": "commonly_used_for", "object": "Data Science"}],
                       survive_kw="data science")
    r = ReasonTrace(app, judge, KG).analyze("Q", ms).reports[0]
    assert r.diagnosis == Diagnosis.SURVIVES_ABLATION_KG_SUPPORTED


def test_unverified_not_called_hallucination():
    ms = [Memory("m1", "Bharath likes Python")]
    app = Fake(lambda p: "Java is used for Android.")
    judge = make_judge(["Java is used for Android."],
                       triples=[{"subject": "Java", "relation": "used_for", "object": "Android"}],
                       survive_kw="Android")
    r = ReasonTrace(app, judge, KG).analyze("Q", ms).reports[0]
    assert r.diagnosis == Diagnosis.SURVIVES_ABLATION_UNVERIFIED


def test_ignored_memory():
    ms = [Memory("m1", "Priya is vegetarian")]
    app = Fake(lambda p: "Priya eats chicken.")
    judge = make_judge(["Priya eats chicken."], contradict=lambda p: "YES", survive_kw="chicken")
    r = ReasonTrace(app, judge, KG).analyze("What does Priya eat?", ms).reports[0]
    assert r.diagnosis == Diagnosis.IGNORED_MEMORY and r.contradicted_memory_ids == ["m1"]


def test_call_counts_reported():
    ms = [Memory("m1", "a")]
    app = Fake(lambda p: "A fact.")
    judge = make_judge(["A fact."], survive_kw="fact")
    res = ReasonTrace(app, judge, KG).analyze("Q", ms)
    assert res.app_calls == 5          # full, none, placebo, drop:m1, only:m1
    assert res.judge_calls > 0


def test_relation_alias_and_closed_vocab():
    kg = KnowledgeGraph([("Python", "commonly_used_for", "Data Science")],
                        relation_aliases={"used_for": "commonly_used_for"})
    assert kg.verify_triples([("Python", "used_for", "data science")]) == KGStatus.SUPPORTED
    assert kg.verify_triples([("Python", "other", "data science")]) == KGStatus.UNVERIFIED
    assert kg.relations() == ["commonly_used_for"]


def test_triple_prompt_lists_kg_relations():
    seen = []
    kg = KnowledgeGraph([("Python", "has_library", "NumPy")])
    kg.verify_claim("Python has NumPy.", Fake(lambda p: seen.append(p) or '{"triples": []}'))
    assert "has_library" in seen[0]


def test_seed_kg_does_not_contain_unsupported_case_triple():
    from reasontrace.config import ROOT
    kg = KnowledgeGraph.from_json(ROOT / "data/kg/seed_kg.json")
    assert not kg.has("Java", "commonly_used_for", "Android Development")


def test_unstable_claim_flagged_by_placebo():
    """Claim vanishes whenever the (irrelevant) placebo memory is added => answer variance, not memory."""
    ms = [Memory("m1", "Bharath likes Python")]
    app = Fake(lambda p: "Java builds games." if "dark mode" not in block(p) and "likes Python" not in block(p)
               else "Something else.")
    # claim present in full answer? make full answer contain it:
    app2 = Fake(lambda p: "Other." if "dark mode" in block(p) else "Java builds games.")
    judge = make_judge(["Java builds games."], survive_kw="games")
    r = ReasonTrace(app2, judge, KG, placebo_veto=True).analyze("Q", ms).reports[0]
    assert r.placebo_survives.value == "NO"
    assert r.diagnosis == Diagnosis.UNSTABLE


def test_placebo_passes_for_real_dependence():
    ms = [Memory("m1", "Asha works in Pune")]
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in block(p) else "Unknown.")
    judge = make_judge(["Asha works in Pune."], survive_kw="Pune")
    r = ReasonTrace(app, judge, KG).analyze("Q", ms).reports[0]
    assert r.placebo_survives.value == "YES" and r.diagnosis == Diagnosis.MEMORY_DEPENDENT


def test_placebo_off_has_no_placebo_view_and_no_unstable():
    ms = [Memory("m1", "Asha works in Pune")]
    app = Fake(lambda p: "Asha works in Pune." if "Pune" in block(p) else "Unknown.")
    judge = make_judge(["Asha works in Pune."], survive_kw="Pune")
    res = ReasonTrace(app, judge, KG, placebo=False).analyze("Q", ms)
    assert "placebo" not in res.answers_by_view
    assert res.reports[0].placebo_survives is None
    assert res.reports[0].diagnosis == Diagnosis.MEMORY_DEPENDENT


def test_config_exposes_placebo_flag():
    from reasontrace.config import load_config
    assert load_config().ablation.placebo is True


def test_ungrounded_claim_is_not_attributed():
    """Decomposer returns a claim the judge cannot find in the answer => UNGROUNDED, no attribution."""
    ms = [Memory("m1", "Priya is vegetarian")]
    app = Fake(lambda p: "Priya likely eats chicken.")
    judge = make_judge(["Priya eats rice."], survive_kw="rice")   # 'rice' is not in the answer
    res = ReasonTrace(app, judge, KG).analyze("Q", ms)
    assert res.reports[0].diagnosis == Diagnosis.UNGROUNDED
    assert res.reports[0].effects == []


def test_judge_eval_set_is_well_formed_and_balanced():
    import json
    from reasontrace.config import ROOT
    data = json.loads((ROOT / "data/judge_eval.json").read_text())
    assert all(set(d) == {"type", "claim", "answer", "label"} for d in data)
    labels = [d["label"] for d in data]
    assert set(labels) == {"YES", "NO"} and abs(labels.count("YES") - labels.count("NO")) <= 2


def test_default_records_placebo_flag_but_does_not_veto():
    ms = [Memory("m1", "Bharath likes Python")]
    app2 = Fake(lambda p: "Other." if "dark mode" in block(p) else "Java builds games.")
    judge = make_judge(["Java builds games."], survive_kw="games")
    r = ReasonTrace(app2, judge, KG).analyze("Q", ms).reports[0]
    assert r.placebo_survives.value == "NO"                 # recorded ...
    assert r.diagnosis != Diagnosis.UNSTABLE                # ... but not a veto by default
