"""Core data types shared across the pipeline."""
from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Tri(str, Enum):
    """Three-valued outcome. UNKNOWN = parse failure / model error, never silently NO."""
    YES = "YES"
    NO = "NO"
    UNKNOWN = "UNKNOWN"


class KGStatus(str, Enum):
    SUPPORTED = "SUPPORTED"
    CONTRADICTED = "CONTRADICTED"
    UNVERIFIED = "UNVERIFIED"      # open-world: absence != falsehood
    NOT_RUN = "NOT_RUN"


class Diagnosis(str, Enum):
    MEMORY_DEPENDENT = "MEMORY_DEPENDENT"
    STALE_MEMORY_DEPENDENT = "STALE_MEMORY_DEPENDENT"
    SURVIVES_ABLATION_KG_SUPPORTED = "SURVIVES_ABLATION_KG_SUPPORTED"
    SURVIVES_ABLATION_UNVERIFIED = "SURVIVES_ABLATION_UNVERIFIED"
    SURVIVES_ABLATION_KG_CONTRADICTED = "SURVIVES_ABLATION_KG_CONTRADICTED"
    IGNORED_MEMORY = "IGNORED_MEMORY"        # answer contradicts a stored memory
    EXCLUDED = "EXCLUDED"                    # not attributable (meta statement / unresolved pronoun)
    UNGROUNDED = "UNGROUNDED"                # judge cannot find the claim in the answer it came from
    UNSTABLE = "UNSTABLE"                    # claim not reproduced under a null (placebo) intervention
    INCONCLUSIVE = "INCONCLUSIVE"            # judge errors / UNKNOWN


@dataclass
class Memory:
    id: str
    text: str
    created_at: float = 0.0                  # unix time or logical clock
    supersedes: Optional[str] = None         # id of the memory this one replaces


@dataclass
class MemoryEffect:
    """Counterfactual result for one memory w.r.t. one claim."""
    memory_id: str
    necessary: Tri = Tri.UNKNOWN     # claim lost when this memory removed?
    sufficient: Tri = Tri.UNKNOWN    # claim kept when ONLY this memory kept?


@dataclass
class ClaimReport:
    claim: str
    effects: list[MemoryEffect] = field(default_factory=list)
    exclusion_reason: str = ""
    grounded: Optional[Tri] = None           # sanity check: claim present in its own source answer?
    survives_full_ablation: Tri = Tri.UNKNOWN
    placebo_survives: Optional[Tri] = None   # None = placebo not run
    kg_status: KGStatus = KGStatus.NOT_RUN
    diagnosis: Diagnosis = Diagnosis.INCONCLUSIVE
    responsible_memory_ids: list[str] = field(default_factory=list)  # necessary or sufficient
    contradicted_memory_ids: list[str] = field(default_factory=list)  # memories the claim conflicts with


# ---- benchmark ground truth ----
@dataclass
class BenchmarkCase:
    case_id: str
    category: str                    # clean | conflict | stale | parametric | unsupported | multi_support
    question: str
    memories: list[Memory]
    # per-claim ground truth
    claims: list[dict]               # {text, expected_diagnosis, responsible_memory_ids, kg_expected}
    app_behavior: str = "faithful"   # faithful | prefer_oldest | ignore_memory
    split: str = "dev"               # dev (used for tuning) | test (held out, never tune on it)
