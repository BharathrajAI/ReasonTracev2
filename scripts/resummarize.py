"""Recompute the summary tables from a SAVED results file, optionally excluding cases (sensitivity analysis).
   python scripts/resummarize.py experiments/results/eval_test_XXXX.json --exclude clean_05,clean_06
No model calls. Does not touch the frozen files."""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
from reasontrace.evaluation import (ClaimRecord, by_category, by_role, format_table, summarize,
                                    summarize_flag, summarize_reasoning)

ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--exclude", default="", help="comma-separated case ids to drop")
ap.add_argument("--tau", type=float, default=None)
a = ap.parse_args()
d = json.load(open(a.path))
drop = {c for c in a.exclude.split(",") if c}
fields = set(ClaimRecord.__dataclass_fields__)
records = [ClaimRecord(**{k: v for k, v in r.items() if k in fields}) for r in d["records"] if r["case_id"] not in drop]
tau = d["tau"] if a.tau is None else a.tau
cases = {r.case_id for r in records}
print(f"{a.path} | mode={d.get('mode', 'end_to_end')} split={d['split']} freeze={str(d.get('freeze'))[:16]}")
print(f"excluded cases: {sorted(drop) or 'none'} | {len(cases)} cases, {sum(r.matched for r in records)}/{len(records)} labeled claims matched\n")
print(format_table(summarize(records, tau)))
fl = summarize_flag(records)
print(f"\nPlacebo flag: flagged {fl['flagged']}/{fl['n']}, ReasonTrace wrong on {fl['errors']}, flagged-and-wrong {fl['flagged_and_wrong']}")
rs = summarize_reasoning(records)
if rs["n_total"]:
    print(f"Reasoning: {rs['n']} evaluable of {rs['n_total']} | acc={rs['acc']:.2f} always-SOUND={rs['claim_only_acc']:.2f} diagnosis-derived={rs['diag_only_acc']:.2f}")
bc = by_category(records)
print("\nDiagnosis accuracy by category:")
for cat, v in sorted(bc.items()):
    print(f"  {cat:<16}" + "".join(f"{s}={v[s][0]}/{v[s][1]}  " for s in ("reasontrace", "loo_only", "placebo_veto", "entail_pipeline")))
