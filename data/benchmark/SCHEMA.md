# Benchmark case schema (one JSON file per case)
category: clean | conflict | stale | parametric | unsupported | multi_support
memories: [{id, text, created_at, supersedes}]
claims[]: {text, expected_diagnosis, responsible_memory_ids, kg_expected}
  expected_diagnosis ∈ Diagnosis enum (src/reasontrace/schemas.py)
Aim: 40+ cases, ≥5 per category, 2 annotators, report agreement (Cohen's kappa).
app_behavior: faithful | prefer_oldest | ignore_memory  (simulated app, see app_profiles.py)

## Annotation rules
1. FORCED CLAIM: the labeled claim must be forced by the question (yes/no or single-slot),
   so the app cannot satisfy the question without asserting it. Open-ended questions
   ("what is X used for?") make label matching unreliable.
2. Split: new cases start as `dev`. Mark ~40% as `test` and never change prompts after
   looking at test results.
3. Few-shot examples in prompts must not overlap with any case.
