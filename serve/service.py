"""Audit service layer shared by the API, the dashboard and the CLI.

Lives OUTSIDE src/ on purpose: the frozen evaluation code (see scripts/freeze.py) is not modified.

Design notes
- Clients are created PER REQUEST (see build_clients): the cache uses SQLite, whose connections must stay in
  the thread that created them, and web servers run requests on worker threads.
- Settings match scripts/run_eval.py, so benchmark cases audited here hit the same LLM cache and return
  instantly on a machine that already ran the evaluation.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import reasontrace
from reasontrace.app_profiles import PROFILES
from reasontrace.config import Config, load_config
from reasontrace.diagnosis.classifier import superseded_ids
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.llm import OllamaClient
from reasontrace.pipeline import ReasonTrace, TraceResult
from reasontrace.schemas import Memory

ROOT = Path(__file__).resolve().parents[1]
KG_CHOICES = {"benchmark KG": "data/kg/bench_kg.json", "seed KG": "data/kg/seed_kg.json"}
MAX_MEMORIES = 12            # views = 2M+3: keep cost bounded


@dataclass
class AuditOptions:
    sufficiency: bool = True
    placebo: bool = True
    reasoning: bool = True
    app_profile: str = "faithful"
    kg: str = "data/kg/bench_kg.json"


class AuditInputError(ValueError):
    """Bad user input (maps to HTTP 422 / a friendly UI message)."""


class CountingProxy:
    """Forwards to an LLM client and reports every request (for live progress). Attributes pass through."""
    def __init__(self, inner, on_request: Callable[[str], None] | None = None, label: str = ""):
        self._inner, self._cb, self._label = inner, on_request, label

    def ask(self, prompt, *, json_mode=False):
        if self._cb:
            self._cb(self._label)
        return self._inner.ask(prompt, json_mode=json_mode)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def build_clients(cfg: Config | None = None, on_request: Callable[[str], None] | None = None):
    cfg = cfg or load_config()
    cache = Path(cfg.cache_path)
    cache = cache if cache.is_absolute() else ROOT / cache
    app = OllamaClient(cfg.app_model, cfg.temperature, cfg.seed, str(cache))
    judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, str(cache))
    if on_request:
        return CountingProxy(app, on_request, "app"), CountingProxy(judge, on_request, "judge")
    return app, judge


def load_kg(path: str) -> KnowledgeGraph:
    p = Path(path)
    return KnowledgeGraph.from_json(p if p.is_absolute() else ROOT / p)


def make_reasontrace(app, judge, opts: AuditOptions) -> ReasonTrace:
    if opts.app_profile not in PROFILES:
        raise AuditInputError(f"unknown app profile {opts.app_profile!r}; choose from {sorted(PROFILES)}")
    return ReasonTrace(app, judge, load_kg(opts.kg), opts.sufficiency, PROFILES[opts.app_profile],
                       opts.placebo, always_run_extras=True, reasoning=opts.reasoning)


def normalize_memories(raw: list[dict]) -> list[Memory]:
    """Dicts {id?, text, created_at?, supersedes?} -> Memory list. Ids default to m1.., times to 1.."""
    if not raw:
        raise AuditInputError("at least one memory is required")
    if len(raw) > MAX_MEMORIES:
        raise AuditInputError(f"at most {MAX_MEMORIES} memories per audit (cost grows as 2M+3 model views)")
    out, seen = [], set()
    for i, m in enumerate(raw, 1):
        text = (m.get("text") or "").strip()
        if not text:
            raise AuditInputError(f"memory {i} has no text")
        mid = (m.get("id") or f"m{i}").strip()
        if mid in seen:
            raise AuditInputError(f"duplicate memory id {mid!r}")
        seen.add(mid)
        ts = m.get("created_at")
        out.append(Memory(mid, text, float(i) if ts in (None, "") else float(ts), (m.get("supersedes") or None)))
    for m in out:
        if m.supersedes and m.supersedes not in seen:
            raise AuditInputError(f"memory {m.id!r} supersedes unknown id {m.supersedes!r}")
        if m.supersedes == m.id:
            raise AuditInputError(f"memory {m.id!r} cannot supersede itself")
    return out


def parse_memory_line(line: str) -> dict:
    """CLI syntax: 'text'  or  'text @m1' meaning 'this memory supersedes m1'."""
    if " @" in line:
        text, sup = line.rsplit(" @", 1)
        return {"text": text.strip(), "supersedes": sup.strip()}
    return {"text": line.strip()}


def audit(question: str, memories: list[Memory], rt: ReasonTrace, answer: str | None = None) -> dict:
    if not (question or "").strip():
        raise AuditInputError("a question is required")
    return result_to_dict(rt.analyze(question.strip(), memories, answer=(answer or None)), memories, rt)


def _v(x):
    return None if x is None else getattr(x, "value", x)


def result_to_dict(res: TraceResult, memories: list[Memory], rt: ReasonTrace | None = None) -> dict:
    stale = superseded_ids(memories)
    return {
        "version": reasontrace.__version__,
        "question": res.question,
        "answer": res.answer,
        "memories": [{"id": m.id, "text": m.text, "created_at": m.created_at, "supersedes": m.supersedes,
                      "superseded": m.id in stale} for m in memories],
        "claims": [{
            "index": i, "claim": r.claim, "diagnosis": r.diagnosis.value, "reasoning": r.reasoning.value,
            "step_valid": _v(r.step_valid), "premises": list(r.premises), "inherited_from": list(r.inherited_from),
            "responsible_memory_ids": list(r.responsible_memory_ids),
            "contradicted_memory_ids": list(r.contradicted_memory_ids),
            "kg_status": r.kg_status.value, "survives_full_ablation": r.survives_full_ablation.value,
            "placebo_survives": _v(r.placebo_survives), "grounded": _v(r.grounded),
            "exclusion_reason": r.exclusion_reason,
            "effects": [{"memory_id": e.memory_id, "necessary": e.necessary.value, "sufficient": e.sufficient.value}
                        for e in r.effects],
        } for i, r in enumerate(res.reports)],
        "links": {str(k): v for k, v in res.links.items()},
        "views": dict(res.answers_by_view),
        "cost": {"app_views": res.app_views, "app_requests": res.app_requests,
                 "judge_requests": res.judge_requests, "real_app_calls": res.app_calls,
                 "real_judge_calls": res.judge_calls},
    }


def preset_cases() -> list:
    """Benchmark cases usable as demo presets (instant if the evaluation cache exists)."""
    from reasontrace.benchmark import load_all
    cases = []
    for sub in ("cases", "generated", "natural"):
        cases += load_all(ROOT / "data/benchmark" / sub)
    return cases
