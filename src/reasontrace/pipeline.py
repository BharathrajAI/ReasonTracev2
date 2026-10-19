"""question + memories -> interventions -> claims -> per-claim diagnosis."""
from __future__ import annotations
from dataclasses import dataclass, field
from .claims.decomposer import decompose
from .diagnosis.classifier import classify
from .diagnosis.contradiction import contradicts
from .intervention.engine import analyze_claim, run_interventions, build_app_prompt
from .knowledge.kg import KnowledgeGraph
from .claims.filters import exclusion_reason
from .claims.judge import claim_survives
from .schemas import ClaimReport, Diagnosis, KGStatus, Memory, Tri


@dataclass
class TraceResult:
    question: str
    answer: str
    reports: list[ClaimReport] = field(default_factory=list)
    answers_by_view: dict[str, str] = field(default_factory=dict)
    app_calls: int = 0          # uncached (real) calls
    app_views: int = 0          # logical interventions = cache-independent cost
    judge_calls: int = 0


class ReasonTrace:
    def __init__(self, app_llm, judge_llm, kg: KnowledgeGraph,
                 sufficiency: bool = True, prompt_builder=build_app_prompt,
                 placebo: bool = True, always_run_extras: bool = False):
        self.app, self.judge, self.kg = app_llm, judge_llm, kg
        self.sufficiency, self.prompt_builder, self.placebo = sufficiency, prompt_builder, placebo
        self.always_run_extras = always_run_extras   # eval mode: KG/contradiction checks even for UNSTABLE claims

    def analyze(self, question: str, memories: list[Memory],
                answer: str | None = None) -> TraceResult:
        a0, j0 = getattr(self.app, "calls", 0), getattr(self.judge, "calls", 0)
        views = run_interventions(question, memories, self.app,
                                  self.sufficiency, self.prompt_builder, self.placebo)
        answer = answer if answer is not None else views["full"]
        result = TraceResult(question, answer, answers_by_view=views, app_views=len(views))

        for claim in decompose(answer, self.judge):
            reason = exclusion_reason(claim)
            if reason:
                result.reports.append(ClaimReport(claim=claim, exclusion_reason=reason,
                                                  diagnosis=Diagnosis.EXCLUDED))
                continue
            grounded = claim_survives(claim, answer, self.judge)   # control: claim must be in its source
            if grounded != Tri.YES:
                result.reports.append(ClaimReport(
                    claim=claim, grounded=grounded,
                    diagnosis=Diagnosis.UNGROUNDED if grounded == Tri.NO else Diagnosis.INCONCLUSIVE))
                continue
            report = analyze_claim(claim, views, memories, self.judge)
            report.grounded = grounded
            if report.survives_full_ablation == Tri.YES and (report.placebo_survives != Tri.NO or self.always_run_extras):  # extra checks
                report.contradicted_memory_ids = [
                    m.id for m in memories
                    if contradicts(claim, m.text, self.judge) == Tri.YES]
                if not report.contradicted_memory_ids:
                    report.kg_status = self.kg.verify_claim(claim, self.judge)
            result.reports.append(classify(report, memories))

        result.app_calls = getattr(self.app, "calls", 0) - a0
        result.judge_calls = getattr(self.judge, "calls", 0) - j0
        return result
