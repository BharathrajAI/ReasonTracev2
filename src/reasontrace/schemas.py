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


class ReasoningStatus(str, Enum):
    """Status of a claim as the CONCLUSION of a stated reasoning step."""
    NOT_RUN = "NOT_RUN"                       # reasoning layer off, or link extraction failed
    NO_PREMISES = "NO_PREMISES"               # answer gives no reason for this claim
    SOUND = "SOUND"                           # premises are fine and support the conclusion
    INHERITS_STALE = "INHERITS_STALE"         # an ancestor premise relies on an outdated memory
    INHERITS_IGNORED = "INHERITS_IGNORED"     # an ancestor premise contradicts a stored memory
    INHERITS_KG_CONTRADICTED = "INHERITS_KG_CONTRADICTED"
    INVALID_STEP = "INVALID_STEP"             # premises do not support the conclusion (non-sequitur)
    INHERITS_UNRELIABLE = "INHERITS_UNRELIABLE"   # an ancestor premise is unstable / ungrounded / inconclusive
    REST_ON_UNVERIFIED = "REST_ON_UNVERIFIED"     # an ancestor premise could not be verified (open world)
    INCONCLUSIVE = "INCONCLUSIVE"             # step judge failed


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
    premises: list[int] = field(default_factory=list)          # indices of reports that this claim rests on
    reasoning: ReasoningStatus = ReasoningStatus.NOT_RUN
    step_valid: Optional[Tri] = None
    inherited_from: list[int] = field(default_factory=list)    # ancestor reports causing the status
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
