# Roadmap
P1 Foundation (done in scaffold): config, schemas, deterministic cached LLM client, strict parsing, memory store with supersession.
P2 Core (DONE): claims/decomposer, claims/judge, intervention/engine (necessity + sufficiency + full ablation).
P3 Diagnosis (DONE): knowledge/kg (open-world), diagnosis/classifier (stale-aware), pipeline, scripts/run_case.py.
P4 Evaluation (built, not yet run): generator, baselines, metrics, run_eval.py. Next: run dev, then test ONCE.
P3b Reasoning layer (built, unvalidated on real models): reasoning.py, reason_* benchmark categories, scripts/eval_reasoning.py.
P4b (v0.4.0) Placebo = flag not veto (dev evidence); entail_pipeline baseline; known_in_memory stress category; inspect_results.py.
P4c (v0.5.0) freeze guard (scripts/freeze.py; run_eval refuses test split if anything changed), natural-case folder, diagnosis-derived reasoning baseline.
P5 Delivery (DONE, outside the frozen files): serve/ (service + FastAPI), dashboard/, scripts/analyze.py, scripts/check_setup.py, docs.
P6 Paper: results, failure analysis, related work (add FActScore, SAFE, ContextCite, LongMemEval after verifying).
