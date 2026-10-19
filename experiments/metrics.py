"""Pure metric helpers (unit-tested). Bootstrap resamples CASES (claims within a case are not independent)."""
from __future__ import annotations
import random


def set_counts(pred: set, gold: set) -> tuple[int, int, int]:
    return len(pred & gold), len(pred - gold), len(gold - pred)      # tp, fp, fn


def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def bootstrap_ci(records: list, metric, n: int = 1000, seed: int = 0, key=lambda r: r.case_id):
    by_case: dict = {}
    for r in records:
        by_case.setdefault(key(r), []).append(r)
    ids, rng, vals = list(by_case), random.Random(seed), []
    for _ in range(n):
        sample = [r for cid in rng.choices(ids, k=len(ids)) for r in by_case[cid]]
        v = metric(sample)
        if v == v:                      # skip NaN
            vals.append(v)
    if not vals:
        return float("nan"), float("nan")
    vals.sort()
    return vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))]
