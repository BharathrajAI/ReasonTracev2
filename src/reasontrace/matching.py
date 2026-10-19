"""Match produced claims to labeled claims (word-overlap; replace with LLM matching later)."""
from __future__ import annotations
import re


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def overlap(a: str, b: str) -> float:
    wa, wb = _words(a), _words(b)
    return len(wa & wb) / len(wa | wb) if wa | wb else 0.0


def best_match(label_text: str, produced: list[str], min_score: float = 0.4) -> int | None:
    """Index of the produced claim most similar to label_text, or None if too dissimilar."""
    if not produced:
        return None
    scores = [overlap(label_text, p) for p in produced]
    i = max(range(len(scores)), key=scores.__getitem__)
    return i if scores[i] >= min_score else None


def match_claim(label_text: str, produced: list[str], judge, top_n: int = 3) -> int | None:
    """Overlap shortlist, then LLM-confirm same-fact in BOTH directions. Avoids pairing a label with a wrong claim."""
    from .claims.judge import claim_survives
    from .schemas import Tri
    ranked = sorted(range(len(produced)), key=lambda i: -overlap(label_text, produced[i]))[:top_n]
    for i in ranked:
        if overlap(label_text, produced[i]) > 0 \
                and claim_survives(label_text, produced[i], judge) == Tri.YES \
                and claim_survives(produced[i], label_text, judge) == Tri.YES:   # mutual entailment
            return i
    return None
