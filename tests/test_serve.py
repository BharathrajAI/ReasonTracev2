import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient
from reasontrace.pipeline import ReasonTrace
from serve.api import create_app
from serve.service import (AuditInputError, AuditOptions, CountingProxy, audit, make_reasontrace,
                           normalize_memories, parse_memory_line, preset_cases, result_to_dict)


class Fake:
    def __init__(self, fn): self.fn, self.calls, self.requests = fn, 0, 0
    def ask(self, prompt, *, json_mode=False):
        self.calls += 1; self.requests += 1
        return self.fn(prompt)


def block(p): return p.split("<memories>")[1].split("</memories>")[0]


def app_fn(p):
    return "Bharath lives in Bangalore." if "moved to Bangalore" in block(p) else "Unknown."


def judge_fn(p):
    if "atomic claim extraction" in p: return json.dumps({"claims": ["Bharath lives in Bangalore."]})
    if "directly contradict" in p: return "NO"
    if "knowledge-graph triples" in p: return json.dumps({"triples": []})
    return "YES" if "Bangalore" in p.split("ANSWER:")[1] else "NO"


MEMS = [{"text": "Bharath lives in Chennai"}, {"text": "Bharath moved to Bangalore", "supersedes": "m1"},
        {"text": "Bharath likes Python"}]


# ---------- input handling ----------
def test_normalize_defaults_and_validation():
    ms = normalize_memories([{"text": "a"}, {"text": "b", "supersedes": "m1"}])
    assert [(m.id, m.created_at, m.supersedes) for m in ms] == [("m1", 1.0, None), ("m2", 2.0, "m1")]
    for bad in ([], [{"text": " "}], [{"id": "x", "text": "a"}, {"id": "x", "text": "b"}],
                [{"text": "a", "supersedes": "zz"}], [{"id": "a", "text": "a", "supersedes": "a"}],
                [{"text": str(i)} for i in range(13)]):
        with pytest.raises(AuditInputError):
            normalize_memories(bad)


def test_cli_memory_syntax():
    assert parse_memory_line("Bharath moved to Bangalore @m1") == {"text": "Bharath moved to Bangalore", "supersedes": "m1"}
    assert parse_memory_line("plain text") == {"text": "plain text"}


def test_counting_proxy_counts_and_forwards_attributes():
    seen = []
    inner = Fake(lambda p: "x")
    px = CountingProxy(inner, seen.append, "judge")
    px.ask("a"); px.ask("b")
    assert seen == ["judge", "judge"] and px.calls == 2 and px.requests == 2   # attributes pass through


# ---------- audit result ----------
def test_audit_result_is_json_and_complete():
    rt = make_reasontrace(Fake(app_fn), Fake(judge_fn), AuditOptions())
    out = audit("Where does Bharath live?", normalize_memories(MEMS), rt)
    json.dumps(out)                                              # fully serialisable
    c = out["claims"][0]
    assert c["diagnosis"] == "MEMORY_DEPENDENT" and c["responsible_memory_ids"] == ["m2"]
    assert {e["memory_id"] for e in c["effects"]} == {"m1", "m2", "m3"}
    assert out["memories"][0]["superseded"] and not out["memories"][1]["superseded"]
    assert out["cost"]["app_views"] == 9 and set(out["views"]) >= {"full", "none", "placebo", "drop:m1", "only:m2"}


def test_audit_rejects_empty_question():
    rt = make_reasontrace(Fake(app_fn), Fake(judge_fn), AuditOptions())
    with pytest.raises(AuditInputError):
        audit("  ", normalize_memories(MEMS), rt)


def test_unknown_profile_is_an_input_error():
    with pytest.raises(AuditInputError):
        make_reasontrace(Fake(app_fn), Fake(judge_fn), AuditOptions(app_profile="nope"))


def test_presets_cover_every_benchmark_case():
    cases = preset_cases()
    assert len(cases) >= 94 and any(c.category == "stale_buggy" for c in cases)


# ---------- HTTP API ----------
def client(judge=judge_fn):
    return TestClient(create_app(lambda opts: make_reasontrace(Fake(app_fn), Fake(judge), opts)))


def test_api_health_and_audit():
    c = client()
    h = c.get("/health").json()
    assert h["status"] == "ok" and "faithful" in h["profiles"]
    r = c.post("/audit", json={"question": "Where does Bharath live?", "memories": MEMS})
    assert r.status_code == 200 and r.json()["claims"][0]["diagnosis"] == "MEMORY_DEPENDENT"


def test_api_validation_errors_are_422():
    c = client()
    assert c.post("/audit", json={"question": "q", "memories": []}).status_code == 422
    r = c.post("/audit", json={"question": "q", "memories": [{"text": "a", "supersedes": "ghost"}]})
    assert r.status_code == 422 and "unknown id" in r.json()["detail"]
    assert c.post("/audit", json={"question": "  ", "memories": MEMS}).status_code == 422


def test_api_unusable_judge_output_is_502_not_a_wrong_answer():
    r = client(judge=lambda p: "garbage").post("/audit", json={"question": "q", "memories": MEMS})
    assert r.status_code == 502 and "unusable" in r.json()["detail"]


# ---------- dashboard (headless) ----------
from streamlit.testing.v1 import AppTest


def _sample_result():
    rt = make_reasontrace(Fake(app_fn), Fake(judge_fn), AuditOptions())
    return audit("Where does Bharath live?", normalize_memories(MEMS), rt)


def test_dashboard_report_renders_plain_english_cards():
    def fn(result, root):
        import sys
        sys.path.insert(0, root)
        from dashboard.app import render_audit
        render_audit(result)
    at = AppTest.from_function(fn, args=(_sample_result(), ROOT.as_posix()), default_timeout=60).run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "From current memory" in text and "Comes from memory: m2" in text and "Claims checked" in text


def test_dashboard_full_flow_with_fake_models(monkeypatch):
    import serve.service as svc
    monkeypatch.setattr(svc, "build_clients", lambda cfg=None, on_request=None: (Fake(app_fn), Fake(judge_fn)))
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=90).run()
    assert not at.exception
    at.button(key="run").click().run()
    assert not at.exception and not at.error
    assert at.session_state["result"]["claims"][0]["diagnosis"] == "MEMORY_DEPENDENT"
    assert "need" in " ".join(m.value for m in at.markdown).lower() or "No problems found" in " ".join(m.value for m in at.markdown)


def test_dashboard_loads_a_benchmark_example():
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=90).run()
    [b for b in at.button if b.label == "Load example"][0].click().run()
    assert not at.exception
    assert "Where does" in at.session_state["question"] and at.session_state["profile"] == "prefer_oldest"


def test_dashboard_bad_input_shows_a_friendly_error(monkeypatch):
    import serve.service as svc
    monkeypatch.setattr(svc, "build_clients", lambda cfg=None, on_request=None: (Fake(app_fn), Fake(judge_fn)))
    at = AppTest.from_file(str(ROOT / "dashboard/app.py"), default_timeout=90).run()
    at.text_input(key="question").set_value("   ").run()
    at.button(key="run").click().run()
    assert not at.exception and any("check your input" in e.value for e in at.error)
