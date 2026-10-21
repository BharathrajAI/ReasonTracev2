# Contributions (revised after literature verification, Oct 19 2026)

Do NOT claim: first memory ablation; first claim/statement-level ablation attribution (ContextCite, NeurIPS 2024);
first parametric-vs-contextual distinction; invention of stale-memory detection; survival-after-ablation proves
parametric storage.

C1  Black-box (text-only) claim-level intervention on PERSISTENT MEMORIES with necessity, sufficiency and
    full-ablation tests (handles redundant support; leave-one-out alone cannot).
C2  Null-intervention (placebo) control + grounding check: separates memory influence from instability of the
    answer or the judge. Report the UNSTABLE / UNGROUNDED / EXCLUDED rates.
C3  Supersession-aware stale-memory and ignored-memory diagnoses at claim level.
C4  Open-world KG verdicts (supported / contradicted / unverified) for memory-independent claims.
C4b Reasoning layer: links between STATED reasoning steps, step-validity (non-sequitur) check, and propagation
    of premise diagnoses to conclusions (e.g. stale-by-inheritance). Scope: the reasoning the answer's TEXT states,
    not the model's internal reasoning (say so explicitly in the paper).
C5  ReasonTrace-Bench (synthetic, ground truth by construction) + natural cases; judge-validation set.
C6  Empirical comparison vs embedding-similarity and LLM-entailment baselines and vs ablated variants
    (loo_only, no_placebo), with cost reported as logical requests.

Evidence status: NONE of C1-C6 (incl. C4b) is empirically supported yet. Dev results so far are for debugging only.
