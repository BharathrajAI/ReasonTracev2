"""Per-claim evaluation of ReasonTrace, two ablation variants, and two non-causal baselines.

All five systems are scored on the SAME matched claims. Variants 'no_placebo' and 'loo_only' are
re-classified offline from the same interventions (controlled comparison, no extra calls).
"""
from __future__ import annotations
import copy
from dataclasses import dataclass, field
from .baselines.embedding import embedding_scores
from .baselines.entailment import supporting_memories
from .diagnosis.classifier import classify, superseded_ids
from .matching import match_claim
from .schemas import Diagnosis, Tri

DEP = {"MEMORY_DEPENDENT", "STALE_MEMORY_DEPENDENT"}
INDEP = {"SURVIVES_ABLATION_KG_SUPPORTED", "SURVIVES_ABLATION_UNVERIFIED",
         "SURVIVES_ABLATION_KG_CONTRADICTED", "IGNORED_MEMORY"}
RT_SYSTEMS = ("reasontrace", "no_placebo", "loo_only")
ALL_SYSTEMS = RT_SYSTEMS + ("entailment", "embedding")


@dataclass
class ClaimRecord:
    case_id: str
    category: str
    split: str
    label_claim: str
    gold_diag: str
    gold_resp: list
    matched: bool = False
    produced_claim: str = ""
    superseded: list = field(default_factory=list)
    systems: dict = field(default_factory=dict)     # name -> {"diag":..., "resp":[...]}
    emb_scores: dict = field(default_factory=dict)  # memory_id -> cosine


def reclassify(report, memories, variant: str):
    r = copy.deepcopy(report)
    if r.diagnosis in (Diagnosis.EXCLUDED, Diagnosis.UNGROUNDED):
        return r
    if variant == "no_placebo":
        r.placebo_survives = None
    elif variant == "loo_only":                     # leave-one-out: ignore the sufficiency test
        for e in r.effects:
            e.sufficient = Tri.NO
    return classify(r, memories)


def run_case_eval(case, rt, judge, embedder):
    res = rt.analyze(case.question, case.memories)
    produced = [r.claim for r in res.reports]
    sup = sorted(superseded_ids(case.memories))
    records = []
    for lab in case.claims:
        rec = ClaimRecord(case.case_id, case.category, case.split, lab["text"],
                          lab["expected_diagnosis"], lab["responsible_memory_ids"], superseded=sup)
        idx = match_claim(lab["text"], produced, judge)
        if idx is not None:
            r = res.reports[idx]
            rec.matched, rec.produced_claim = True, r.claim
            rec.systems["reasontrace"] = {"diag": r.diagnosis.value, "resp": list(r.responsible_memory_ids)}
            for v in ("no_placebo", "loo_only"):
                rr = reclassify(r, case.memories, v)
                rec.systems[v] = {"diag": rr.diagnosis.value, "resp": list(rr.responsible_memory_ids)}
            rec.systems["entailment"] = {"resp": supporting_memories(r.claim, case.memories, judge)}
            rec.systems["embedding"] = {}
            rec.emb_scores = embedding_scores(r.claim, case.memories, embedder)
        records.append(rec)
    cost = {"case_id": case.case_id, "memories": len(case.memories), "app_views": res.app_views,
            "real_app_calls": res.app_calls, "real_judge_calls": res.judge_calls,
            "claims_produced": len(produced), "claims_matched": sum(r.matched for r in records)}
    return records, cost


# ---------- scoring ----------
def _pred(rec, system, tau):
    s = rec.systems.get(system)
    if s is None:
        return None
    if system in RT_SYSTEMS:
        d = s["diag"]
        dep = True if d in DEP else False if d in INDEP else None      # None = abstain
        return {"dep": dep, "resp": set(s["resp"]) if dep is not None else set(),
                "stale": d == "STALE_MEMORY_DEPENDENT", "diag": d}
    resp = set(s["resp"]) if system == "entailment" else {m for m, sc in rec.emb_scores.items() if sc >= tau}
    return {"dep": bool(resp), "resp": resp, "stale": bool(resp & set(rec.superseded)), "diag": None}


def metric_fns(system: str, tau: float):
    from experiments.metrics import prf, set_counts

    def matched(recs): return [r for r in recs if r.matched]

    def dep_acc(recs):
        rs = matched(recs)
        ok = sum((p := _pred(r, system, tau))["dep"] is not None and p["dep"] == (r.gold_diag in DEP) for r in rs)
        return ok / len(rs) if rs else float("nan")

    def attr_f1(recs):
        tp = fp = fn = 0
        for r in matched(recs):
            a, b, c = set_counts(_pred(r, system, tau)["resp"], set(r.gold_resp))
            tp, fp, fn = tp + a, fp + b, fn + c
        return prf(tp, fp, fn)[2]

    def stale_f1(recs):
        tp = fp = fn = 0
        for r in matched(recs):
            g, p = r.gold_diag == "STALE_MEMORY_DEPENDENT", _pred(r, system, tau)["stale"]
            tp, fp, fn = tp + (g and p), fp + (p and not g), fn + (g and not p)
        return prf(tp, fp, fn)[2] if (tp + fp + fn) else float("nan")

    def diag_acc(recs):
        rs = matched(recs)
        return sum(_pred(r, system, tau)["diag"] == r.gold_diag for r in rs) / len(rs) if rs else float("nan")

    def coverage(recs):
        rs = matched(recs)
        return sum(_pred(r, system, tau)["dep"] is not None for r in rs) / len(rs) if rs else float("nan")

    fns = {"dep_acc": dep_acc, "attr_F1": attr_f1, "stale_F1": stale_f1, "coverage": coverage}
    if system in RT_SYSTEMS:
        fns["diag_acc"] = diag_acc
    return fns


def choose_tau(records, default: float = 0.6) -> float:
    """Pick the embedding threshold on DEV records only (never on test)."""
    dev = [r for r in records if r.matched and r.split == "dev" and r.emb_scores]
    if not dev:
        return default
    cands = sorted({max(r.emb_scores.values()) for r in dev} | {default})
    best = max(cands, key=lambda t: sum(
        bool({m for m, s in r.emb_scores.items() if s >= t}) == (r.gold_diag in DEP) for r in dev))
    return best


def summarize(records, tau: float, n_boot: int = 1000):
    from experiments.metrics import bootstrap_ci
    rows = []
    for system in ALL_SYSTEMS:
        row = {"system": system}
        for name, fn in metric_fns(system, tau).items():
            v = fn(records)
            lo, hi = bootstrap_ci([r for r in records if r.matched], fn, n_boot) if name != "coverage" else (v, v)
            row[name] = (v, lo, hi)
        rows.append(row)
    return rows


def format_table(rows) -> str:
    cols = ["dep_acc", "attr_F1", "stale_F1", "diag_acc", "coverage"]
    out = [f"{'system':<13}" + "".join(f"{c:>26}" for c in cols)]
    for r in rows:
        cells = []
        for c in cols:
            if c not in r:
                cells.append(f"{'-':>26}")
            else:
                v, lo, hi = r[c]
                cells.append(f"{v:>8.2f} [{lo:.2f}, {hi:.2f}]".rjust(26) if c != "coverage" else f"{v:>26.2f}")
        out.append(f"{r['system']:<13}" + "".join(cells))
    return "\n".join(out)
