"""HTTP audit service.   uvicorn serve.api:app --port 8000     (docs at http://localhost:8000/docs)

POST /audit  {question, memories:[{id?,text,created_at?,supersedes?}], answer?, options?}  ->  claim-level audit
The application under audit is represented by a prompt profile + the local app model. To audit YOUR application,
see docs/INTEGRATION.md.
"""
from __future__ import annotations
from typing import Callable

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import reasontrace
from reasontrace.config import load_config
from reasontrace.llm.parsing import ParseError
from reasontrace.app_profiles import PROFILES
from serve.service import (MAX_MEMORIES, AuditInputError, AuditOptions, audit, build_clients, make_reasontrace,
                           normalize_memories)


class MemoryIn(BaseModel):
    id: str | None = None
    text: str
    created_at: float | None = None
    supersedes: str | None = None


class OptionsIn(BaseModel):
    sufficiency: bool = True
    placebo: bool = True
    reasoning: bool = True
    app_profile: str = "faithful"
    kg: str = "data/kg/bench_kg.json"


class AuditIn(BaseModel):
    question: str
    memories: list[MemoryIn] = Field(min_length=1, max_length=MAX_MEMORIES)
    answer: str | None = Field(default=None, description="audit this answer instead of letting the app answer")
    options: OptionsIn = OptionsIn()


def create_app(factory: Callable[[AuditOptions], tuple] | None = None) -> FastAPI:
    """`factory(options) -> (ReasonTrace)`; injectable so tests can run without a model server."""
    api = FastAPI(title="ReasonTrace audit service", version=reasontrace.__version__)

    def default_factory(opts: AuditOptions):
        app_llm, judge_llm = build_clients(load_config())        # per request: SQLite cache is thread-bound
        return make_reasontrace(app_llm, judge_llm, opts)

    build = factory or default_factory

    @api.get("/health")
    def health():
        cfg = load_config()
        return {"status": "ok", "version": reasontrace.__version__, "app_model": cfg.app_model,
                "judge_model": cfg.judge_model, "profiles": sorted(PROFILES)}

    @api.post("/audit")
    def audit_endpoint(body: AuditIn):
        try:
            opts = AuditOptions(**body.options.model_dump())
            memories = normalize_memories([m.model_dump() for m in body.memories])
            rt = build(opts)
            return audit(body.question, memories, rt, body.answer)
        except AuditInputError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except ParseError as e:
            raise HTTPException(status_code=502, detail=f"the judge model returned unusable output: {e}")
        except ConnectionError as e:
            raise HTTPException(status_code=503, detail=f"model server unreachable (is Ollama running?): {e}")

    return api


app = create_app()
