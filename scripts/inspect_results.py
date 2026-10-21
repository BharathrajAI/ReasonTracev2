"""Error analysis from a saved results file.
   python scripts/inspect_results.py experiments/results/eval_dev_XXXX.json --wrong
   python scripts/inspect_results.py <file> --category stale_faithful
"""
import argparse, json
ap = argparse.ArgumentParser()
ap.add_argument("path"); ap.add_argument("--wrong", action="store_true"); ap.add_argument("--category", default="")
ap.add_argument("--system", default="reasontrace")
a = ap.parse_args()
d = json.load(open(a.path))
print(f"mode={d.get('mode', 'end_to_end')} {d['version']} app={d['app']} judge={d['judge']} split={d['split']} tau={d['tau']:.3f}\n")
shown = 0
for r in d["records"]:
    if a.category and r["category"] != a.category:
        continue
    s = r["systems"]
    if not r["matched"]:
        if not (a.wrong or a.category): continue
        print(f"[MISS] {r['case_id']}: label claim never produced: {r['label_claim']}")
        print(f"   answer: {r.get('answer')}")
        for pc in r.get('produced_all', []):
            print(f"   produced: {pc['claim']} -> {pc['diag']} {pc['excluded']}")
        print()
        continue
    pred = s.get(a.system, {}).get("diag")
    bad = r["gold_diag"] is not None and pred != r["gold_diag"]
    if a.wrong and not bad:
        continue
    shown += 1
    print(f"{'WRONG' if bad else 'ok   '} {r['case_id']} [{r['category']}]")
    print(f"   answer        : {r.get('answer')}")
    print(f"   label claim   : {r['label_claim']}\n   produced claim: {r['produced_claim']}  {('[EXCLUDED: ' + r['exclusion_reason'] + ']') if r.get('exclusion_reason') else ''}")
    print(f"   all produced  : " + ' | '.join(f"{pc['claim']} -> {pc['diag']}/{pc['reasoning']}" for pc in r.get('produced_all', [])))
    print(f"   links         : {r.get('links')}")
    print(f"   gold          : {r['gold_diag']}  responsible={r['gold_resp']}")
    for name in ("reasontrace", "placebo_veto", "loo_only", "entail_pipeline"):
        if name in s:
            print(f"   {name:<15}: {s[name].get('diag')}  resp={s[name].get('resp')}")
    if "reasoning" in s.get("reasontrace", {}):
        print(f"   reasoning     : gold={r.get('gold_reasoning')} pred={s['reasontrace']['reasoning']}")
    print(f"   placebo flag  : {r.get('unstable_flag')}   embedding scores: "
          f"{ {k: round(v, 2) for k, v in r['emb_scores'].items()} }\n")
print(f"{shown} record(s) shown")
