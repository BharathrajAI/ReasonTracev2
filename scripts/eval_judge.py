"""Validate the claim-survival judge on labeled pairs:  python scripts/eval_judge.py
The judge is the measuring instrument; report its accuracy in the paper."""
import json
import sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasontrace.claims.judge import claim_survives
from reasontrace.config import load_config, ROOT
from reasontrace.llm import OllamaClient

cfg = load_config()
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cfg.cache_path)
data = json.loads((ROOT / "data/judge_eval.json").read_text())

by_type = defaultdict(lambda: [0, 0])
wrong = []
unknown = 0
for ex in data:
    pred = claim_survives(ex["claim"], ex["answer"], judge).value
    unknown += pred == "UNKNOWN"
    ok = pred == ex["label"]
    by_type[ex["type"]][0] += ok
    by_type[ex["type"]][1] += 1
    if not ok:
        wrong.append((ex, pred))

total_ok = sum(v[0] for v in by_type.values())
print(f"Judge model: {cfg.judge_model}\nOverall accuracy: {total_ok}/{len(data)} ({total_ok/len(data):.0%}); UNKNOWN outputs: {unknown}\n")
for t, (a, n) in sorted(by_type.items()):
    print(f"  {t:<14} {a}/{n}")
for ex, pred in wrong:
    print(f"\n  WRONG [{ex['type']}] label={ex['label']} predicted={pred}\n    claim: {ex['claim']}\n    answer: {ex['answer']}")
