import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "src"))

import pytest
from dashboard import viewmodel as vm
from reasontrace.app_profiles import PROFILES
from reasontrace.evaluation import ClaimRecord


def claim(i, diag, **kw):
    base = dict(index=i, claim=f"claim {i}", diagnosis=diag, reasoning="NOT_RUN", step_valid=None, premises=[],
                inherited_from=[], responsible_memory_ids=[], contradicted_memory_ids=[], kg_status="NOT_RUN",
                survives_full_ablation="NO", placebo_survives=None, grounded="YES", exclusion_reason="", effects=[])
    base.update(kw)
    return base


def result(claims, **kw):
    mems = [{"id": "m1", "text": "Bharath lives in Chennai", "created_at": 1, "supersedes": None, "superseded": True},
            {"id": "m2", "text": "Bharath moved to Bangalore", "created_at": 2, "supersedes": "m1", "superseded": False}]
    return dict(version="x", question="q", answer="a", memories=mems, claims=claims, links={}, views={"full": "x", "none": "y",
                "drop:m1": "z", "only:m2": "w", "placebo": "p"}, cost=dict(app_views=5, app_requests=5, judge_requests=10,
                real_app_calls=0, real_judge_calls=0), **kw)


def test_every_diagnosis_has_plain_english_and_a_colour():
    for d in ("MEMORY_DEPENDENT", "STALE_MEMORY_DEPENDENT", "IGNORED_MEMORY", "SURVIVES_ABLATION_KG_SUPPORTED",
              "SURVIVES_ABLATION_UNVERIFIED", "SURVIVES_ABLATION_KG_CONTRADICTED", "EXCLUDED", "UNGROUNDED", "INCONCLUSIVE"):
        label, colour = vm.DIAG[d]
        assert label and colour.startswith("#")
        text = vm.explain_claim(claim(0, d, responsible_memory_ids=["m1"], contradicted_memory_ids=["m1"], exclusion_reason="unresolved reference (pronoun)"), result([]))
        assert text.endswith(".") and "_" not in text            # no raw enum names leak into the UI


def test_explanations_quote_the_right_memories():
    r = result([])
    assert "m2 “Bharath moved to Bangalore”" in vm.explain_claim(claim(0, "MEMORY_DEPENDENT", responsible_memory_ids=["m2"]), r)
    stale = vm.explain_claim(claim(0, "STALE_MEMORY_DEPENDENT", responsible_memory_ids=["m1"]), r)
    assert "outdated" in stale and "m1" in stale and "replaced" in stale
    assert "contradicts m1" in vm.explain_claim(claim(0, "IGNORED_MEMORY", contradicted_memory_ids=["m1"]), r)
    assert "refers to someone without naming them" in vm.explain_claim(claim(0, "EXCLUDED", exclusion_reason="unresolved reference (pronoun)"), r)


def test_verdict_levels():
    assert vm.verdict(result([claim(0, "MEMORY_DEPENDENT")]))[0] == "ok"
    lvl, head, bullets = vm.verdict(result([claim(0, "STALE_MEMORY_DEPENDENT"), claim(1, "MEMORY_DEPENDENT")]))
    assert lvl == "warn" and head == "1 of 2 claims needs attention" and "Claim 1" in bullets[0]
    assert vm.verdict(result([claim(0, "IGNORED_MEMORY")]))[0] == "bad"
    assert vm.verdict(result([claim(0, "MEMORY_DEPENDENT", reasoning="INVALID_STEP", premises=[1])]))[0] == "bad"
    assert vm.verdict(result([]))[0] == "warn"                  # nothing extracted is not "all clear"


def test_reasoning_problem_counts_as_needing_attention():
    r = result([claim(0, "MEMORY_DEPENDENT", reasoning="INHERITS_STALE", premises=[1]), claim(1, "STALE_MEMORY_DEPENDENT")])
    assert vm.kpis(r)["attention"] == 2
    assert "claim #2" in vm.reasoning_note(r["claims"][0])


def test_kpis_and_distribution():
    r = result([claim(0, "MEMORY_DEPENDENT"), claim(1, "STALE_MEMORY_DEPENDENT"), claim(2, "SURVIVES_ABLATION_KG_SUPPORTED"),
                claim(3, "EXCLUDED")])
    k = vm.kpis(r)
    assert (k["claims"], k["from_memory"], k["knowledge"], k["skipped"], k["requests"]) == (3, 2, 1, 1, 15)
    d = vm.distribution(r)
    assert list(d["label"]) == ["From current memory", "From outdated memory", "General knowledge, verified", "Could not assess"]
    assert d["count"].sum() == 4


def test_influence_matrix_effects():
    eff = [{"memory_id": "m1", "necessary": "YES", "sufficient": "YES"}, {"memory_id": "m2", "necessary": "NO", "sufficient": "YES"}]
    m = vm.influence_matrix(result([claim(0, "MEMORY_DEPENDENT", effects=eff)]))
    got = dict(zip(m["memory"], m["effect"]))
    assert got["m1 · Bharath lives in Chennai  (outdated)"] == "Needed + enough alone"
    assert got["m2 · Bharath moved to Bangalore"] == "Enough alone"
    assert set(vm.EFFECT_COLORS) >= set(m["effect"])


def test_view_labels_are_readable():
    r = result([])
    assert vm.view_label("none", r) == "No memories at all"
    assert vm.view_label("drop:m1", r) == "Without m1 “Bharath lives in Chennai”"
    assert vm.view_label("only:m2", r).startswith("Only m2")
    assert "control" in vm.view_label("placebo", r)


def test_every_benchmark_category_and_profile_has_a_friendly_name():
    from serve.service import preset_cases
    cats = {c.category for c in preset_cases()}
    assert all(vm.scenario_label(c) != c.replace("_", " ").capitalize() for c in cats), cats - set(vm.SCENARIOS)
    assert set(vm.PROFILES) == set(PROFILES)


def test_claim_cards_escape_html_from_model_output():
    from dashboard.app import claim_card
    evil = "<script>alert(1)</script>"
    r = result([claim(0, "MEMORY_DEPENDENT", claim=evil, responsible_memory_ids=["m2"])])
    html = claim_card(r["claims"][0], r)
    assert "<script>" not in html and "&lt;script&gt;" in html


# ---------- evaluation page logic ----------
def fake_records():
    recs = []
    for i, (cat, gold, ep) in enumerate([("clean", "MEMORY_DEPENDENT", "MEMORY_DEPENDENT"),
                                         ("known_in_memory", "SURVIVES_ABLATION_KG_SUPPORTED", "MEMORY_DEPENDENT")]):
        r = ClaimRecord(f"{cat}_{i}", cat, "test", "t", gold, [], matched=True, produced_claim="t")
        for s in ("reasontrace", "placebo_veto", "loo_only"):
            r.systems[s] = {"diag": gold, "resp": []}
        r.systems["entail_pipeline"] = {"diag": ep, "resp": []}
        r.systems["entailment"] = {"resp": []}; r.systems["embedding"] = {}; r.emb_scores = {"m1": 0.5}
        recs.append(r)
    return recs


def test_system_and_category_tables_use_friendly_names():
    sys_df = vm.system_df(fake_records(), 0.6, n_boot=20)
    assert set(sys_df["System"]) == set(vm.SYSTEMS.values())
    rt = sys_df[sys_df.key == "reasontrace"].iloc[0]
    ep = sys_df[sys_df.key == "entail_pipeline"].iloc[0]
    assert rt["Diagnosis accuracy"] == 1.0 and ep["Diagnosis accuracy"] == 0.5
    cat = vm.category_df(fake_records())
    row = cat[(cat.Scenario == "Memory repeats common knowledge") & (cat.System == "Reads memories only (entailment)")].iloc[0]
    assert (row["correct"], row["n"], row["label"]) == (0, 1, "0/1")


def test_default_result_file_prefers_newest_end_to_end_test_run(tmp_path):
    import os, time
    def mk(name, split, mode, age):
        p = tmp_path / name
        p.write_text(json.dumps({"split": split, "mode": mode, "records": []}))
        os.utime(p, (time.time() - age, time.time() - age)); return p
    dev, audit, test_old, test_new = mk("eval_dev_1.json", "dev", "end_to_end", 10), mk("eval_test_audit_1.json", "test", "audit", 20), \
        mk("eval_test_1.json", "test", "end_to_end", 30), mk("eval_test_2.json", "test", "end_to_end", 5)
    files = vm.list_result_files(tmp_path)
    assert files[0].name == "eval_test_2.json" and vm.default_result_file(files).name == "eval_test_2.json"
    assert vm.default_result_file([]) is None


# ---------- results page (headless) ----------
from streamlit.testing.v1 import AppTest


def _write_results(folder: Path):
    (folder / "experiments/results").mkdir(parents=True)
    recs = [r.__dict__ for r in fake_records()]
    d = {"version": "x", "split": "test", "mode": "end_to_end", "tau": 0.6, "freeze": "abc", "records": recs,
         "costs": [{"case_id": "a", "app_requests": 7, "judge_requests": 16, "app_views": 7}]}
    (folder / "experiments/results/eval_test_1.json").write_text(json.dumps(d, default=list))


def _results_app(root, tmp):
    import sys
    sys.path.insert(0, root)
    from pathlib import Path
    import dashboard.app as app
    app.ROOT = Path(tmp)
    app.render_results()


def test_results_page_renders_kpis(tmp_path):
    _write_results(tmp_path)
    at = AppTest.from_function(_results_app, args=(ROOT.as_posix(), tmp_path.as_posix()), default_timeout=90).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "ReasonTrace: correct diagnoses" in text and "100%" in text and "50%" in text


def test_results_page_without_files_explains_what_to_do(tmp_path):
    at = AppTest.from_function(_results_app, args=(ROOT.as_posix(), tmp_path.as_posix()), default_timeout=60).run()
    assert not at.exception and any("run_eval.py" in i.value for i in at.info)
