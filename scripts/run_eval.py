"""Full evaluation.  Run DEV first, TEST once at the very end:
   python scripts/run_eval.py --split dev --limit 10     (timing check)
   python scripts/run_eval.py --split dev
   python scripts/run_eval.py --split test               (do NOT tune after seeing this)
Flags: --categories a,b  --kg path  --out path  --seed N
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

import reasontrace
from reasontrace.app_profiles import PROFILES
from reasontrace.baselines.embedding import OllamaEmbedder
from reasontrace.benchmark import load_all
from reasontrace.config import load_config
from reasontrace.evaluation import audit_answer, by_category, by_role, choose_tau, fill_embeddings, format_table, run_case_eval, summarize, summarize_flag, summarize_reasoning
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.llm import OllamaClient
from reasontrace.pipeline import ReasonTrace

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--categories", default="")
ap.add_argument("--kg", default="data/kg/bench_kg.json")
ap.add_argument("--seed", type=int, default=None)
ap.add_argument("--out", default="")
ap.add_argument("--no-warmup", action="store_true")
ap.add_argument("--force", action="store_true", help="run test split without a valid freeze (results are marked NOT FROZEN)")
ap.add_argument("--audit", action="store_true",
                help="reason_* cases: audit a CONTROLLED answer (premises stated explicitly) instead of the app's own text")
a = ap.parse_args()

cfg = load_config()
seed = cfg.seed if a.seed is None else a.seed
app = OllamaClient(cfg.app_model, cfg.temperature, seed, cfg.cache_path)
judge = OllamaClient(cfg.judge_model, cfg.temperature, seed, cfg.cache_path)
emb = OllamaEmbedder(cfg.embed_model)
kg = KnowledgeGraph.from_json(ROOT / a.kg)

cases = (load_all(ROOT / "data/benchmark/cases") + load_all(ROOT / "data/benchmark/generated")
         + load_all(ROOT / "data/benchmark/natural"))
if a.split != "all":
    cases = [c for c in cases if c.split == a.split]
if a.categories:
    keep = set(a.categories.split(","))
    cases = [c for c in cases if c.category in keep]
if a.limit:
    cases = cases[:a.limit]
frozen_digest = None
if a.split in ("test", "all"):
    from reasontrace.freeze import check_freeze
    ok, cur, changed = check_freeze(ROOT)
    if not ok and not a.force:
        print("REFUSING to run the test split: the system/benchmark differs from the frozen state.")
        print("Changed since freeze:", changed[:15], "..." if len(changed) > 15 else "")
        print("If this is intentional, re-freeze (scripts/freeze.py) and disclose it; or use --force (marks results NOT FROZEN).")
        sys.exit(2)
    frozen_digest = cur if ok else "NOT FROZEN"
    print(f"TEST SPLIT. Freeze: {frozen_digest[:16]}. Do not change prompts/code after looking at these numbers.")
print(f"MODE: {'AUDIT of controlled answers (reason_* only)' if a.audit else 'end-to-end (app text)'}")
print(f"ReasonTrace {reasontrace.__version__} | app={cfg.app_model} judge={cfg.judge_model} seed={seed} | {len(cases)} cases")

if not a.no_warmup:       # fill the cache with ALL app answers first, so the app model is loaded once
    from reasontrace.intervention.engine import run_interventions
    print("Warm-up: app answers for all cases ...")
    for n, case in enumerate(cases, 1):
        run_interventions(case.question, case.memories, app, cfg.ablation.run_sufficiency,
                          PROFILES[case.app_behavior], cfg.ablation.placebo)
        print(f"  warm [{n}/{len(cases)}]", end="\r", flush=True)
    print()

records, costs, failures, t0 = [], [], [], time.time()
for n, case in enumerate(cases, 1):
    rt = ReasonTrace(app, judge, kg, cfg.ablation.run_sufficiency, PROFILES[case.app_behavior],
                     cfg.ablation.placebo, always_run_extras=True, reasoning=cfg.ablation.reasoning)
    try:
        recs, cost = run_case_eval(case, rt, judge, None, answer=audit_answer(case) if a.audit else None)   # embeddings batched below
        records += recs; costs.append(cost)
    except Exception as e:                                  # keep going; report at the end
        failures.append((case.case_id, repr(e)))
    print(f"  [{n}/{len(cases)}] {case.case_id} ({time.time() - t0:.0f}s)", flush=True)

print("Embedding pass (one model load) ...")
fill_embeddings(records, emb)

tau_path = ROOT / "experiments/results/tau.json"
full_dev = a.split in ("dev", "all") and not a.categories and not a.limit
if full_dev and any(r.split == "dev" for r in records):     # tau is chosen ONCE, on the whole dev split
    tau = choose_tau(records); tau_path.write_text(json.dumps({"tau": tau})); tau_src = "chosen on FULL dev, saved"
else:
    tau = json.loads(tau_path.read_text())["tau"] if tau_path.exists() else 0.6
    tau_src = "loaded from tau.json" if tau_path.exists() else "default (no full-dev run yet)"
total = sum(len(c.claims) for c in cases)
matched = sum(r.matched for r in records)
print(f"\nEmbedding threshold tau={tau:.3f} ({tau_src}). Labeled claims matched: {matched}/{total}"
      f" | case failures: {len(failures)}")
rows = summarize(records, tau)
print("\n" + format_table(rows))
cats = {}
for r in records:
    if r.matched and r.gold_diag is not None:
        c = cats.setdefault(r.category, [0, 0]); c[0] += r.systems["reasontrace"]["diag"] == r.gold_diag; c[1] += 1
fl = summarize_flag(records)
print(f"\nPlacebo FLAG calibration: flagged {fl['flagged']}/{fl['n']} claims; ReasonTrace wrong on {fl['errors']}; "
      f"of flagged, wrong={fl['flagged_and_wrong']}; error rate flagged={fl['error_rate_flagged']:.2f} vs unflagged={fl['error_rate_unflagged']:.2f}")
rs = summarize_reasoning(records)
if rs["n_total"]:
    print(f"\nReasoning: {rs['n']} evaluable of {rs['n_total']} labeled conclusions (premise-complete answers only)")
if rs["n"]:
    print(f"  Baselines: always-SOUND={rs['claim_only_acc']:.2f}  diagnosis-derived={rs['diag_only_acc']:.2f}  "
          "(diagnosis-derived: stale/ignored/KG-contradicted conclusion -> inherits, else SOUND)")
    print(f"  Reasoning (conclusion claims, n={rs['n']}): ReasonTrace acc={rs['acc']:.2f} "
          f"[{rs['ci'][0]:.2f}, {rs['ci'][1]:.2f}] vs claim-only baseline {rs['claim_only_acc']:.2f}")
    print("  confusion (gold, predicted):", rs["confusion"])
bc = by_category(records)
print("\nDiagnosis accuracy by category (correct/n; abstentions count as wrong):")
print(f"  {'category':<16}" + "".join(f"{s:>17}" for s in ("reasontrace", "placebo_veto", "loo_only", "entail_pipeline")))
for cat, d in sorted(bc.items()):
    print(f"  {cat:<16}" + "".join(f"{d[s][0]:>11}/{d[s][1]:<5}" for s in ("reasontrace", "placebo_veto", "loo_only", "entail_pipeline")))
roles = by_role(records)
if roles:
    print("\nBy role (correct/n; abstentions count as wrong):")
    for g, d in roles.items():
        print(f"  {g:<36}" + "".join(f"{sn}={d[sn][0]}/{d[sn][1]}  " for sn in ("reasontrace", "loo_only", "entail_pipeline")))
print("Mean LOGICAL requests/case (cache-independent, method cost only):",
      {k: round(sum(c[k] for c in costs) / max(1, len(costs)), 1) for k in ("app_requests", "judge_requests")})
print(f"Real LLM work this run: app {app.calls} calls, {app.tokens} tokens, {app.seconds:.0f}s model time | "
      f"judge {judge.calls} calls, {judge.tokens} tokens, {judge.seconds:.0f}s | hidden thinking chars: {app.thinking_chars + judge.thinking_chars}")
print("Mean real (uncached) calls/case (depends on cache state):",
      {k: round(sum(c[k] for c in costs) / max(1, len(costs)), 1) for k in ("real_app_calls", "real_judge_calls")})
out = Path(a.out) if a.out else ROOT / f"experiments/results/eval_{a.split}{'_audit' if a.audit else ''}_{int(time.time())}.json"
out.write_text(json.dumps({"version": reasontrace.__version__, "app": cfg.app_model, "judge": cfg.judge_model,
                           "seed": seed, "split": a.split, "freeze": frozen_digest, "mode": "audit" if a.audit else "end_to_end", "tau": tau, "failures": failures, "costs": costs,
                           "records": [r.__dict__ for r in records]}, indent=1, default=list))
print("saved", out)
for f in failures:
    print("FAILED", f)
