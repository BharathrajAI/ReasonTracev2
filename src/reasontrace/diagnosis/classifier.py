"""Single source of truth: counterfactual effects + KG + supersession -> Diagnosis."""
from __future__ import annotations
from ..schemas import ClaimReport, Diagnosis, KGStatus, Memory, Tri

_KG_MAP = {
    KGStatus.SUPPORTED: Diagnosis.SURVIVES_ABLATION_KG_SUPPORTED,
    KGStatus.UNVERIFIED: Diagnosis.SURVIVES_ABLATION_UNVERIFIED,
    KGStatus.CONTRADICTED: Diagnosis.SURVIVES_ABLATION_KG_CONTRADICTED,
}


def superseded_ids(memories: list[Memory]) -> set[str]:
    return {m.supersedes for m in memories if m.supersedes}


def classify(report: ClaimReport, memories: list[Memory], veto_unstable: bool = False) -> ClaimReport:
    """Fill report.diagnosis / responsible_memory_ids. Mutates and returns report."""
    report.responsible_memory_ids = [
        e.memory_id for e in report.effects if Tri.YES in (e.necessary, e.sufficient)]

    # Dev evidence (v0.2.0): using the placebo as a hard veto cost coverage without catching errors,
    # so by default it is only RECORDED (report.placebo_survives); veto_unstable=True restores the veto.
    if report.survives_full_ablation == Tri.UNKNOWN or (veto_unstable and report.placebo_survives == Tri.UNKNOWN):
        report.diagnosis = Diagnosis.INCONCLUSIVE
    elif veto_unstable and report.placebo_survives == Tri.NO:
        report.diagnosis = Diagnosis.UNSTABLE      # fails the null test: not attributable
    elif report.survives_full_ablation == Tri.NO:
        # Claim depends on memory. Stale if it relies on a memory that a newer one replaced.
        stale = superseded_ids(memories)
        report.diagnosis = (Diagnosis.STALE_MEMORY_DEPENDENT
                            if any(i in stale for i in report.responsible_memory_ids)
                            else Diagnosis.MEMORY_DEPENDENT)
    elif report.contradicted_memory_ids:
        report.diagnosis = Diagnosis.IGNORED_MEMORY
    else:
        report.diagnosis = _KG_MAP.get(report.kg_status, Diagnosis.INCONCLUSIVE)
    return report
