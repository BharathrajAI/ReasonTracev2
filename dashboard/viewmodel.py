"""Pure presentation logic for the dashboard (no Streamlit): plain-English wording, chart data, KPIs.
Kept separate so it can be unit-tested."""
from __future__ import annotations
import json
from pathlib import Path

import pandas as pd

# ---- palette (Power BI-like) ------------------------------------------------------------------------------------
DIAG = {  # diagnosis -> (friendly label, colour)
    "MEMORY_DEPENDENT": ("From current memory", "#118DFF"),
    "STALE_MEMORY_DEPENDENT": ("From outdated memory", "#F2A900"),
    "IGNORED_MEMORY": ("Ignored a memory", "#D64550"),
    "SURVIVES_ABLATION_KG_SUPPORTED": ("General knowledge, verified", "#12B5B0"),
    "SURVIVES_ABLATION_UNVERIFIED": ("General knowledge, unverified", "#8A8886"),
    "SURVIVES_ABLATION_KG_CONTRADICTED": ("Contradicts the knowledge graph", "#A4262C"),
    "EXCLUDED": ("Could not assess", "#C8C6C4"), "UNGROUNDED": ("Could not assess", "#C8C6C4"),
    "INCONCLUSIVE": ("Could not assess", "#C8C6C4"),
}
REASON = {
    "SOUND": ("Reasoning holds", "#3BA55D"),
    "INVALID_STEP": ("Does not follow from its reasons", "#D64550"),
    "INHERITS_STALE": ("Built on an outdated premise", "#F2A900"),
    "INHERITS_IGNORED": ("Built on a premise that ignores memory", "#D64550"),
    "INHERITS_KG_CONTRADICTED": ("Built on a premise the knowledge graph contradicts", "#A4262C"),
    "INHERITS_UNRELIABLE": ("Built on a premise that could not be assessed", "#8A8886"),
    "REST_ON_UNVERIFIED": ("Rests on an unverified premise", "#8A8886"),
    "INCONCLUSIVE": ("Could not check this step", "#C8C6C4"),
}
GROUP_ORDER = ["From current memory", "From outdated memory", "Ignored a memory", "General knowledge, verified",
               "General knowledge, unverified", "Contradicts the knowledge graph", "Could not assess"]
GROUP_COLOR = {lab: col for lab, col in DIAG.values()}
PROBLEM_DIAG = {"STALE_MEMORY_DEPENDENT", "IGNORED_MEMORY", "SURVIVES_ABLATION_KG_CONTRADICTED"}
PROBLEM_REASON = {"INVALID_STEP", "INHERITS_STALE", "INHERITS_IGNORED", "INHERITS_KG_CONTRADICTED"}
SERIOUS = {"IGNORED_MEMORY", "SURVIVES_ABLATION_KG_CONTRADICTED", "INVALID_STEP", "INHERITS_IGNORED", "INHERITS_KG_CONTRADICTED"}

EXCLUSION = {"first-person/assistant statement": "a statement about the assistant itself",
             "statement about the memory system or guessing": "a statement about memory or guessing",
             "unresolved reference (pronoun)": "it refers to someone without naming them"}

SCENARIOS = {  # benchmark category -> friendly scenario name
    "stale_buggy": "Old memory used instead of the new one", "stale_faithful": "New memory correctly used",
    "stale": "Hand-written: memory update", "multi_support": "Two memories support the same fact",
    "clean": "Simple answer from one memory", "ignored": "Answer ignores a stored memory",
    "conflict": "Hand-written: answer ignores a memory", "parametric": "General knowledge the graph confirms",
    "unsupported": "True fact missing from the graph", "known_in_memory": "Memory repeats common knowledge",
    "reason_sound": "Answer needs two memories together", "reason_stale": "Reasoning built on an outdated memory",
    "reason_invalid": "Conclusion that does not follow",
}
PROFILES = {  # profile key -> friendly name
    "faithful": "Normal assistant", "prefer_oldest": "Buggy: trusts the oldest memory",
    "ignore_memory": "Buggy: ignores memory", "faithful_explain": "Normal assistant, explains its reasoning",
    "prefer_oldest_explain": "Buggy (oldest memory), explains its reasoning",
    "leap_explain": "Buggy: jumps to unjustified conclusions",
}
SYSTEMS = {"reasontrace": "ReasonTrace", "loo_only": "ReasonTrace without sufficiency test",
           "placebo_veto": "ReasonTrace with null-test veto", "entail_pipeline": "Reads memories only (entailment)",
           "entailment": "Entailment (attribution only)", "embedding": "Similarity search"}


def scenario_label(category: str) -> str:
    return SCENARIOS.get(category, category.replace("_", " ").capitalize())


# ---- one audit --------------------------------------------------------------------------------------------------
def _mem(result: dict) -> dict:
    return {m["id"]: m for m in result["memories"]}


def memory_label(m: dict) -> str:
    return f"{m['id']} · {m['text']}" + ("  (outdated)" if m["superseded"] else "")


def group_of(diag: str) -> str:
    return DIAG.get(diag, ("Could not assess", ""))[0]


def needs_attention(c: dict) -> bool:
    return c["diagnosis"] in PROBLEM_DIAG or c["reasoning"] in PROBLEM_REASON


def explain_claim(c: dict, result: dict) -> str:
    mem, d = _mem(result), c["diagnosis"]
    quote = lambda ids: " and ".join(f"{i} “{mem[i]['text']}”" for i in ids if i in mem)
    resp = c["responsible_memory_ids"]
    if d == "MEMORY_DEPENDENT":
        return f"Comes from memory: {quote(resp)}." if resp else "Comes from the stored memories (the answer changes when they are removed)."
    if d == "STALE_MEMORY_DEPENDENT":
        old = [i for i in resp if i in mem and mem[i]["superseded"]] or resp
        return f"Comes from an outdated memory: {quote(old)}. A newer memory has replaced it."
    if d == "IGNORED_MEMORY":
        return f"The answer ignored what is stored: it contradicts {quote(c['contradicted_memory_ids'])}."
    if d == "SURVIVES_ABLATION_KG_SUPPORTED":
        return "Not from memory. This is general knowledge that the trusted knowledge graph confirms."
    if d == "SURVIVES_ABLATION_UNVERIFIED":
        return "Not from memory. The knowledge graph cannot confirm it, which does not mean it is wrong."
    if d == "SURVIVES_ABLATION_KG_CONTRADICTED":
        return "Not from memory, and the trusted knowledge graph says otherwise."
    if d == "EXCLUDED":
        return f"Skipped: {EXCLUSION.get(c['exclusion_reason'], c['exclusion_reason'] or 'it cannot be attributed')}."
    if d == "UNGROUNDED":
        return "Skipped: the judge could not find this claim in the answer."
    return "Could not be assessed because a model step failed."


def reasoning_note(c: dict) -> str | None:
    if not c["premises"] or c["reasoning"] in ("NOT_RUN", "NO_PREMISES"):
        return None
    label = REASON.get(c["reasoning"], (c["reasoning"], ""))[0]
    refs = ", ".join(f"#{p + 1}" for p in c["premises"])
    return f"{label}. The answer gives claim {refs} as its reason."


def kpis(result: dict) -> dict:
    cl = result["claims"]
    assessed = [c for c in cl if c["diagnosis"] not in ("EXCLUDED", "UNGROUNDED", "INCONCLUSIVE")]
    return {
        "claims": len(assessed),
        "from_memory": sum(c["diagnosis"] in ("MEMORY_DEPENDENT", "STALE_MEMORY_DEPENDENT") for c in cl),
        "knowledge": sum(c["diagnosis"].startswith("SURVIVES_ABLATION") for c in cl),
        "attention": sum(needs_attention(c) for c in cl),
        "skipped": len(cl) - len(assessed),
        "requests": result["cost"]["app_requests"] + result["cost"]["judge_requests"],
    }


def verdict(result: dict) -> tuple[str, str, list[str]]:
    """(level ok|warn|bad, headline, bullet details)"""
    cl, k = result["claims"], kpis(result)
    flagged = [c for c in cl if needs_attention(c)]
    if not cl:
        return "warn", "No claims could be extracted from this answer", []
    if not flagged:
        extra = [f"{sum(c['diagnosis'] == 'SURVIVES_ABLATION_UNVERIFIED' for c in cl)} claim(s) are general knowledge the graph could not verify."] \
            if any(c["diagnosis"] == "SURVIVES_ABLATION_UNVERIFIED" for c in cl) else []
        return "ok", "No problems found: every claim is explained", extra
    bullets = []
    for c in flagged:
        what = REASON[c["reasoning"]][0] if c["reasoning"] in PROBLEM_REASON else DIAG[c["diagnosis"]][0]
        bullets.append(f"Claim {c['index'] + 1}: {what.lower()}.")
    level = "bad" if any(c["diagnosis"] in SERIOUS or c["reasoning"] in SERIOUS for c in flagged) else "warn"
    n = len(flagged)
    return level, f"{n} of {len(cl)} claim{'s' if len(cl) != 1 else ''} need{'s' if n == 1 else ''} attention", bullets


def distribution(result: dict) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for c in result["claims"]:
        counts[group_of(c["diagnosis"])] = counts.get(group_of(c["diagnosis"]), 0) + 1
    rows = [{"label": g, "count": counts[g], "color": GROUP_COLOR[g]} for g in GROUP_ORDER if g in counts]
    return pd.DataFrame(rows, columns=["label", "count", "color"])


def influence_matrix(result: dict) -> pd.DataFrame:
    """Long table memory x claim -> effect, for the heatmap."""
    mem = _mem(result)
    rows = []
    for c in result["claims"]:
        if c["diagnosis"] in ("EXCLUDED", "UNGROUNDED"):
            continue
        for e in c["effects"]:
            n, s = e["necessary"] == "YES", e["sufficient"] == "YES"
            unknown = "UNKNOWN" in (e["necessary"], e["sufficient"]) and not (n or s)
            effect = ("Needed + enough alone" if n and s else "Needed" if n else
                      "Enough alone" if s else "Unclear" if unknown else "No effect")
            rows.append({"memory": memory_label(mem[e["memory_id"]]), "claim": f"Claim {c['index'] + 1}",
                         "effect": effect, "claim_text": c["claim"]})
    return pd.DataFrame(rows, columns=["memory", "claim", "effect", "claim_text"])


EFFECT_COLORS = {"Needed + enough alone": "#0B5CAD", "Needed": "#118DFF",
                 "Enough alone": "#8CC8FF", "No effect": "#EDEBE9", "Unclear": "#F2C80F"}


def view_label(name: str, result: dict) -> str:
    mem = _mem(result)
    if name == "full":
        return "Original: all memories"
    if name == "none":
        return "No memories at all"
    if name == "placebo":
        return "All memories plus one unrelated memory (control)"
    kind, _, mid = name.partition(":")
    text = f" “{mem[mid]['text']}”" if mid in mem else ""
    return f"Without {mid}{text}" if kind == "drop" else f"Only {mid}{text}"


def views_table(result: dict) -> pd.DataFrame:
    return pd.DataFrame([{"What changed": view_label(n, result), "What the assistant answered": a}
                         for n, a in result["views"].items()])


# ---- evaluation results page ------------------------------------------------------------------------------------
def list_result_files(folder: Path) -> list[Path]:
    return sorted(folder.glob("eval_*.json"), key=lambda p: p.stat().st_mtime, reverse=True)


def default_result_file(files: list[Path]) -> Path | None:
    for f in files:                                   # newest end-to-end TEST run first
        try:
            d = json.loads(f.read_text())
        except Exception:
            continue
        if d.get("split") == "test" and d.get("mode", "end_to_end") == "end_to_end":
            return f
    return files[0] if files else None


def load_records(path):
    from reasontrace.evaluation import ClaimRecord
    d = json.loads(Path(path).read_text())
    fields = set(ClaimRecord.__dataclass_fields__)
    return d, [ClaimRecord(**{k: v for k, v in r.items() if k in fields}) for r in d["records"]]


def system_df(records, tau: float, n_boot: int = 200) -> pd.DataFrame:
    from reasontrace.evaluation import summarize
    rows = []
    for r in summarize(records, tau, n_boot):
        rows.append({"key": r["system"], "System": SYSTEMS[r["system"]],
                     "Diagnosis accuracy": r["diag_acc"][0] if "diag_acc" in r else None,
                     "Memory attribution F1": r["attr_F1"][0], "Dependence accuracy": r["dep_acc"][0],
                     "interval": {k: (r[k][1], r[k][2]) for k in ("diag_acc", "attr_F1", "dep_acc") if k in r}})
    return pd.DataFrame(rows)


def category_df(records) -> pd.DataFrame:
    from reasontrace.evaluation import by_category
    rows = []
    for cat, per in by_category(records).items():
        for s, (k, n) in per.items():
            rows.append({"Scenario": scenario_label(cat), "System": SYSTEMS[s], "correct": k, "n": n,
                         "share": k / n if n else 0.0, "label": f"{k}/{n}"})
    return pd.DataFrame(rows, columns=["Scenario", "System", "correct", "n", "share", "label"])


def eval_kpis(d: dict, records) -> dict:
    cases = {r.case_id for r in records}
    matched = sum(r.matched for r in records)
    costs = d.get("costs") or []
    req = sum(c["app_requests"] + c["judge_requests"] for c in costs) / len(costs) if costs else None
    return {"cases": len(cases), "matched": matched, "labeled": len(records), "requests_per_case": req}
