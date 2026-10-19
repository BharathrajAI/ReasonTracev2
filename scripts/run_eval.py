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
from reasontrace.evaluation import choose_tau, format_table, run_case_eval, summarize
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
a = ap.parse_args()

cfg = load_config()
seed = cfg.seed if a.seed is None else a.seed
app = OllamaClient(cfg.app_model, cfg.temperature, seed, cfg.cache_path)
judge = OllamaClient(cfg.judge_model, cfg.temperature, seed, cfg.cache_path)
emb = OllamaEmbedder(cfg.embed_model)
kg = KnowledgeGraph.from_json(ROOT / a.kg)

cases = load_all(ROOT / "data/benchmark/cases") + load_all(ROOT / "data/benchmark/generated")
if a.split != "all":
    cases = [c for c in cases if c.split == a.split]
if a.categories:
    keep = set(a.categories.split(","))
    cases = [c for c in cases if c.category in keep]
if a.limit:
    cases = cases[:a.limit]
if a.split == "test":
    print("WARNING: test split. Do not change prompts/code after looking at these numbers.")
print(f"ReasonTrace {reasontrace.__version__} | app={cfg.app_model} judge={cfg.judge_model} seed={seed} | {len(cases)} cases")

records, costs, failures, t0 = [], [], [], time.time()
for n, case in enumerate(cases, 1):
    rt = ReasonTrace(app, judge, kg, cfg.ablation.run_sufficiency, PROFILES[case.app_behavior],
                     cfg.ablation.placebo, always_run_extras=True)
    try:
        recs, cost = run_case_eval(case, rt, judge, emb)
        records += recs; costs.append(cost)
    except Exception as e:                                  # keep going; report at the end
        failures.append((case.case_id, repr(e)))
    print(f"  [{n}/{len(cases)}] {case.case_id} ({time.time() - t0:.0f}s)", flush=True)

tau_path = ROOT / "experiments/results/tau.json"
if any(r.split == "dev" for r in records):
    tau = choose_tau(records); tau_path.write_text(json.dumps({"tau": tau}))
else:
    tau = json.loads(tau_path.read_text())["tau"] if tau_path.exists() else 0.6
total = sum(len(c.claims) for c in cases)
matched = sum(r.matched for r in records)
print(f"\nEmbedding threshold tau={tau:.3f} (chosen on dev). Labeled claims matched: {matched}/{total}"
      f" | case failures: {len(failures)}")
rows = summarize(records, tau)
print("\n" + format_table(rows))
cats = {}
for r in records:
    if r.matched:
        c = cats.setdefault(r.category, [0, 0]); c[0] += r.systems["reasontrace"]["diag"] == r.gold_diag; c[1] += 1
print("\nReasonTrace diagnosis accuracy by category:", {k: f"{v[0]}/{v[1]}" for k, v in cats.items()})
print("Mean real calls/case:", {k: round(sum(c[k] for c in costs) / max(1, len(costs)), 1)
                               for k in ("app_views", "real_app_calls", "real_judge_calls")})
out = Path(a.out) if a.out else ROOT / f"experiments/results/eval_{a.split}_{int(time.time())}.json"
out.write_text(json.dumps({"version": reasontrace.__version__, "app": cfg.app_model, "judge": cfg.judge_model,
                           "seed": seed, "split": a.split, "tau": tau, "failures": failures, "costs": costs,
                           "records": [r.__dict__ for r in records]}, indent=1, default=list))
print("saved", out)
for f in failures:
    print("FAILED", f)
