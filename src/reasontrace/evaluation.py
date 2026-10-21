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
from .diagnosis.contradiction import contradicts
from .matching import match_claim
from .schemas import Diagnosis, KGStatus, Tri

DEP = {"MEMORY_DEPENDENT", "STALE_MEMORY_DEPENDENT"}
INDEP = {"SURVIVES_ABLATION_KG_SUPPORTED", "SURVIVES_ABLATION_UNVERIFIED",
         "SURVIVES_ABLATION_KG_CONTRADICTED", "IGNORED_MEMORY"}
RT_SYSTEMS = ("reasontrace", "placebo_veto", "loo_only")      # same interventions, different decision rules
DIAG_SYSTEMS = RT_SYSTEMS + ("entail_pipeline",)              # systems that output a full diagnosis
ALL_SYSTEMS = DIAG_SYSTEMS + ("entailment", "embedding")


@dataclass
class ClaimRecord:
    case_id: str
    category: str
    split: str
    label_claim: str
    gold_diag: str | None
    gold_resp: list
    matched: bool = False
    produced_claim: str = ""
    superseded: list = field(default_factory=list)
    systems: dict = field(default_factory=dict)     # name -> {"diag":..., "resp":[...]}
    emb_scores: dict = field(default_factory=dict)  # memory_id -> cosine
    gold_reasoning: str | None = None               # expected ReasoningStatus (conclusion claims only)
    unstable_flag: bool | None = None               # placebo flag (recorded, not a veto)
    exclusion_reason: str = ""                      # why the matched claim was EXCLUDED (if it was)
    answer: str = ""                                # the app's full answer for this case
    produced_all: list = field(default_factory=list)  # every produced claim with its diagnosis/reasoning
    links: dict = field(default_factory=dict)       # reasoning links found (conclusion -> premises)
    memory_texts: dict = field(default_factory=dict)  # id -> text (lets embeddings be computed later, in one batch)


def reclassify(report, memories, variant: str):
    r = copy.deepcopy(report)
    if r.diagnosis in (Diagnosis.EXCLUDED, Diagnosis.UNGROUNDED):
        return r
    if variant == "loo_only":                       # leave-one-out: ignore the sufficiency test
        for e in r.effects:
            e.sufficient = Tri.NO
    return classify(r, memories, veto_unstable=(variant == "placebo_veto"))


def entail_pipeline_diag(claim, memories, judge, kg, resp, superseded) -> str:
    """Non-causal pipeline with the SAME output classes: entailment decides memory dependence,
    supersession links decide stale, a contradiction check decides ignored, the KG handles the rest."""
    if resp:
        return "STALE_MEMORY_DEPENDENT" if set(resp) & set(superseded) else "MEMORY_DEPENDENT"
    if any(contradicts(claim, m.text, judge) == Tri.YES for m in memories):
        return "IGNORED_MEMORY"
    return {KGStatus.SUPPORTED: "SURVIVES_ABLATION_KG_SUPPORTED",
            KGStatus.CONTRADICTED: "SURVIVES_ABLATION_KG_CONTRADICTED",
            KGStatus.UNVERIFIED: "SURVIVES_ABLATION_UNVERIFIED"}.get(kg.verify_claim(claim, judge), "INCONCLUSIVE")


def audit_answer(case) -> str | None:
    """Controlled answer for the reasoning categories: states every labeled premise explicitly, then the
    conclusion. Used to AUDIT a given answer (analyze(answer=...)) so the reasoning layer is measured without
    noise from the app's phrasing. Returns None for categories that have no reasoning structure."""
    if not case.category.startswith("reason_"):
        return None
    concl = [c for c in case.claims if c.get("expected_reasoning")]
    prem = [c for c in case.claims if not c.get("expected_reasoning")]
    if len(concl) != 1 or not prem:
        return None
    strip = lambda t: t.strip().rstrip(".")
    lead = "Yes, " if case.category == "reason_invalid" else ""
    return f"{lead}{strip(concl[0]['text'])} because {' and '.join(strip(p['text']) for p in prem)}."


def run_case_eval(case, rt, judge, embedder=None, answer=None):
    res = rt.analyze(case.question, case.memories, answer=answer)
    produced = [r.claim for r in res.reports]
    sup = sorted(superseded_ids(case.memories))
    produced_all = [{"claim": r.claim, "diag": r.diagnosis.value, "reasoning": r.reasoning.value,
                     "excluded": r.exclusion_reason, "premises": r.premises} for r in res.reports]
    records = []
    for lab in case.claims:
        rec = ClaimRecord(case.case_id, case.category, case.split, lab["text"],
                          lab.get("expected_diagnosis"), lab.get("responsible_memory_ids", []), superseded=sup,
                          gold_reasoning=lab.get("expected_reasoning"))
        rec.answer, rec.produced_all, rec.links = res.answer, produced_all, {str(k): v for k, v in res.links.items()}
        rec.memory_texts = {m.id: m.text for m in case.memories}
        idx = match_claim(lab["text"], produced, judge)
        if idx is not None:
            r = res.reports[idx]
            rec.matched, rec.produced_claim, rec.exclusion_reason = True, r.claim, r.exclusion_reason
            rec.systems["reasontrace"] = {"diag": r.diagnosis.value, "resp": list(r.responsible_memory_ids),
                                          "reasoning": r.reasoning.value}
            rec.unstable_flag = r.placebo_survives == Tri.NO
            for v in ("placebo_veto", "loo_only"):
                rr = reclassify(r, case.memories, v)
                rec.systems[v] = {"diag": rr.diagnosis.value, "resp": list(rr.responsible_memory_ids)}
            resp = supporting_memories(r.claim, case.memories, judge)
            rec.systems["entailment"] = {"resp": resp}
            rec.systems["entail_pipeline"] = {"diag": entail_pipeline_diag(r.claim, case.memories, judge, rt.kg, resp, sup),
                                              "resp": resp}
            rec.systems["embedding"] = {}
            if embedder is not None:                       # else: fill_embeddings() after the loop
                rec.emb_scores = embedding_scores(r.claim, case.memories, embedder)
        records.append(rec)
    cost = {"case_id": case.case_id, "memories": len(case.memories), "app_views": res.app_views,
            "app_requests": res.app_requests, "judge_requests": res.judge_requests,
            "real_app_calls": res.app_calls, "real_judge_calls": res.judge_calls,
            "claims_produced": len(produced), "claims_matched": sum(r.matched for r in records)}
    return records, cost


# ---------- scoring ----------
def _pred(rec, system, tau):
    s = rec.systems.get(system)
    if s is None:
        return None
    if system in DIAG_SYSTEMS:
        d = s["diag"]
        dep = True if d in DEP else False if d in INDEP else None      # None = abstain
        return {"dep": dep, "resp": set(s["resp"]) if dep is not None else set(),
                "stale": d == "STALE_MEMORY_DEPENDENT", "diag": d}
    resp = set(s["resp"]) if system == "entailment" else {m for m, sc in rec.emb_scores.items() if sc >= tau}
    return {"dep": bool(resp), "resp": resp, "stale": bool(resp & set(rec.superseded)), "diag": None}


def metric_fns(system: str, tau: float):
    from experiments.metrics import prf, set_counts

    def matched(recs): return [r for r in recs if r.matched and r.gold_diag is not None]

    def dep_acc(recs):
        rs = matched(recs)
        ok = sum((p := _pred(r, system, tau))["dep"] is not None and p["dep"] == (r.gold_diag in DEP) for r in rs)
        return ok / len(rs) if rs else float("nan")

    def dep_bal(recs):
        rs = matched(recs)
        def rate(group, want):
            ok = sum((p := _pred(r, system, tau))["dep"] is not None and p["dep"] == want for r in group)
            return ok / len(group) if group else float("nan")
        vals = [v for v in (rate([r for r in rs if r.gold_diag in DEP], True),
                            rate([r for r in rs if r.gold_diag not in DEP], False)) if v == v]
        return sum(vals) / len(vals) if vals else float("nan")

    def attr_f1(recs):
        tp = fp = fn = 0
        for r in matched(recs):
            a, b, c = set_counts(_pred(r, system, tau)["resp"], set(r.gold_resp))
            tp, fp, fn = tp + a, fp + b, fn + c
        return prf(tp, fp, fn)[2] if (tp + fp + fn) else float("nan")   # undefined when no memory is involved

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

    fns = {"dep_acc": dep_acc, "dep_bal": dep_bal, "attr_F1": attr_f1, "stale_F1": stale_f1, "coverage": coverage}
    if system in DIAG_SYSTEMS:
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
    from experiments.metrics import bootstrap_ci, wilson_ci
    n_m = len({r.case_id for r in records if r.matched and r.gold_diag is not None})   # cases, not claims
    rows = []
    for system in ALL_SYSTEMS:
        row = {"system": system}
        for name, fn in metric_fns(system, tau).items():
            v = fn(records)
            if name == "coverage":
                lo, hi = v, v
            elif name in ("dep_acc", "diag_acc") and n_m:      # proportions: Wilson (claims ~ independent: 1 per case)
                lo, hi = wilson_ci(round(v * n_m), n_m)
            else:                                              # F1: bootstrap over cases
                lo, hi = bootstrap_ci([r for r in records if r.matched and r.gold_diag is not None], fn, n_boot)
            row[name] = (v, lo, hi)
        rows.append(row)
    return rows


def format_table(rows) -> str:
    cols = ["dep_acc", "dep_bal", "attr_F1", "stale_F1", "diag_acc", "coverage"]
    out = [f"{'system':<16}" + "".join(f"{c:>22}" for c in cols)]
    for r in rows:
        cells = []
        for c in cols:
            if c not in r:
                cells.append(f"{'-':>22}")
            else:
                v, lo, hi = r[c]
                cells.append(f"{v:>5.2f} [{lo:.2f},{hi:.2f}]".rjust(22) if c != "coverage" else f"{v:>22.2f}")
        out.append(f"{r['system']:<16}" + "".join(cells))
    return "\n".join(out)


def summarize_reasoning(records):
    """Reasoning accuracy on labeled CONCLUSION claims vs a claim-only baseline (which can only say SOUND).

    Gold reasoning labels are assigned by construction and assume the app STATES its premises. Reasoning
    that the answer does not state cannot be judged, so a conclusion counts only if every other labeled claim
    of its case (the premises) was also produced: 'evaluable' cases. Both counts are reported.
    """
    from collections import Counter
    from experiments.metrics import wilson_ci
    by_case: dict = {}
    for r in records:
        by_case.setdefault(r.case_id, []).append(r)
    concl = [r for r in records if r.gold_reasoning is not None]
    recs = [r for r in concl if r.matched and all(o.matched for o in by_case[r.case_id] if o is not r)]
    n = len(recs)
    pred = lambda r: r.systems["reasontrace"].get("reasoning")
    k = sum(pred(r) == r.gold_reasoning for r in recs)
    kb = sum(r.gold_reasoning == "SOUND" for r in recs)
    to_reasoning = {"STALE_MEMORY_DEPENDENT": "INHERITS_STALE", "IGNORED_MEMORY": "INHERITS_IGNORED",
                    "SURVIVES_ABLATION_KG_CONTRADICTED": "INHERITS_KG_CONTRADICTED"}
    kd = sum(to_reasoning.get(r.systems["reasontrace"]["diag"], "SOUND") == r.gold_reasoning for r in recs)
    lo, hi = wilson_ci(k, n)
    return {"n": n, "n_total": len(concl), "acc": k / n if n else float("nan"), "ci": (lo, hi),
            "claim_only_acc": kb / n if n else float("nan"),
            "diag_only_acc": kd / n if n else float("nan"),
            "confusion": dict(Counter((r.gold_reasoning, pred(r)) for r in recs))}


def by_role(records):
    """Diagnosis accuracy for premises vs conclusions of the reasoning categories, plus the two-hop
    conclusions (need BOTH memories jointly: where per-memory entailment is structurally blind)."""
    groups = {"reason_* premises": [], "reason_* conclusions": [], "two-hop conclusions (reason_sound)": []}
    for r in records:
        if not r.matched or r.gold_diag is None or not r.category.startswith("reason_"):
            continue
        if r.gold_reasoning is None:
            groups["reason_* premises"].append(r)
        else:
            groups["reason_* conclusions"].append(r)
            if r.category == "reason_sound":
                groups["two-hop conclusions (reason_sound)"].append(r)
    out = {}
    for g, rs in groups.items():
        if rs:
            out[g] = {s: [sum(_pred(r, s, 0.0)["diag"] == r.gold_diag for r in rs), len(rs)] for s in DIAG_SYSTEMS}
    return out



def summarize_flag(records):
    """Calibration of the placebo FLAG: does failing the null test predict a wrong ReasonTrace diagnosis?"""
    recs = [r for r in records if r.matched and r.gold_diag is not None and r.unstable_flag is not None]
    err = lambda r: r.systems["reasontrace"]["diag"] != r.gold_diag
    tp = sum(r.unstable_flag and err(r) for r in recs)
    fp = sum(r.unstable_flag and not err(r) for r in recs)
    fn = sum((not r.unstable_flag) and err(r) for r in recs)
    tn = len(recs) - tp - fp - fn
    div = lambda a, b: a / b if b else float("nan")
    return {"n": len(recs), "flagged": tp + fp, "errors": tp + fn, "flagged_and_wrong": tp,
            "precision": div(tp, tp + fp), "recall": div(tp, tp + fn),
            "error_rate_flagged": div(tp, tp + fp), "error_rate_unflagged": div(fn, fn + tn)}


def by_category(records):
    """{category: {system: (correct, n)}} for the systems that output a full diagnosis."""
    out: dict = {}
    for r in records:
        if not r.matched or r.gold_diag is None:
            continue
        for s in DIAG_SYSTEMS:
            ok = _pred(r, s, 0.0)["diag"] == r.gold_diag
            c = out.setdefault(r.category, {}).setdefault(s, [0, 0])
            c[0] += ok; c[1] += 1
    return out


def fill_embeddings(records, embedder) -> None:
    """Compute embedding scores for matched records that don't have them yet (single model load)."""
    from .baselines.embedding import cosine
    for r in records:
        if r.matched and not r.emb_scores and r.memory_texts:
            ids = list(r.memory_texts)
            vecs = embedder.embed([r.produced_claim] + [r.memory_texts[i] for i in ids])
            r.emb_scores = {i: cosine(vecs[0], v) for i, v in zip(ids, vecs[1:])}
