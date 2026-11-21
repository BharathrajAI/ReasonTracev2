"""Audit one answer from the command line.

  python scripts/analyze.py "Where does Bharath live?" \
      -m "Bharath lives in Chennai" -m "Bharath moved to Bangalore @m1" -m "Bharath likes Python" \
      --profile prefer_oldest

'-m "text @m1"' marks a memory that SUPERSEDES m1. Memories are numbered m1, m2, ... in the order given.
Use --answer to audit a given answer; --json FILE to save the full audit; --no-reasoning / --no-placebo to skip steps.
"""
import argparse, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

from serve.service import (AuditInputError, AuditOptions, audit, build_clients, make_reasontrace,
                           normalize_memories, parse_memory_line)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("question")
ap.add_argument("-m", "--memory", action="append", required=True, metavar="TEXT[ @id]")
ap.add_argument("--answer", default=None)
ap.add_argument("--profile", default="faithful")
ap.add_argument("--kg", default="data/kg/bench_kg.json")
ap.add_argument("--no-reasoning", action="store_true")
ap.add_argument("--no-placebo", action="store_true")
ap.add_argument("--no-sufficiency", action="store_true")
ap.add_argument("--json", default="")
a = ap.parse_args()

try:
    mems = normalize_memories([parse_memory_line(x) for x in a.memory])
    opts = AuditOptions(sufficiency=not a.no_sufficiency, placebo=not a.no_placebo, reasoning=not a.no_reasoning,
                        app_profile=a.profile, kg=a.kg)
    app, judge = build_clients()
    out = audit(a.question, mems, make_reasontrace(app, judge, opts), a.answer)
except AuditInputError as e:
    sys.exit(f"input error: {e}")

print(f"\nQ: {out['question']}\nA: {out['answer']}\n")
print("Memories:")
for m in out["memories"]:
    print(f"  {m['id']}: {m['text']}" + (f"   (supersedes {m['supersedes']})" if m["supersedes"] else "") + ("   [SUPERSEDED]" if m["superseded"] else ""))
for c in out["claims"]:
    print(f"\n[{c['index']}] {c['claim']}\n    diagnosis : {c['diagnosis']}")
    if c["responsible_memory_ids"]:
        print(f"    depends on: {', '.join(c['responsible_memory_ids'])}")
    if c["contradicted_memory_ids"]:
        print(f"    contradicts memory: {', '.join(c['contradicted_memory_ids'])}")
    if c["kg_status"] != "NOT_RUN":
        print(f"    KG        : {c['kg_status']}")
    if c["premises"]:
        print(f"    reasoning : {c['reasoning']} (rests on claims {c['premises']}; step valid: {c['step_valid']})")
    if c["exclusion_reason"]:
        print(f"    excluded  : {c['exclusion_reason']}")
k = out["cost"]
print(f"\nCost: {k['app_requests']} app + {k['judge_requests']} judge requests "
      f"({k['real_app_calls']} + {k['real_judge_calls']} not served from cache)")
if a.json:
    Path(a.json).write_text(json.dumps(out, indent=1)); print("saved", a.json)
