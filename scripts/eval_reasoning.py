"""Validate the two NEW LLM steps (step-validity judge, link extractor):  python scripts/eval_reasoning.py"""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from reasontrace.config import load_config
from reasontrace.llm import OllamaClient
from reasontrace.reasoning import check_step, extract_links

cfg = load_config()
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cfg.cache_path)
data = json.loads((ROOT / "data/reasoning_eval.json").read_text())

ok, unknown, wrong = 0, 0, []
for ex in data["steps"]:
    pred = check_step(ex["premises"], ex["conclusion"], judge).value
    unknown += pred == "UNKNOWN"
    ok += pred == ex["label"]
    if pred != ex["label"]:
        wrong.append((ex, pred))
n = len(data["steps"])
print(f"STEP VALIDITY ({cfg.judge_model}): {ok}/{n} correct; UNKNOWN={unknown}")
for ex, pred in wrong:
    print(f"  WRONG label={ex['label']} pred={pred}: {ex['premises']} => {ex['conclusion']}")

exact = failed = tp = fp = fn = 0
for ex in data["links"]:
    gold = {int(k): sorted(v) for k, v in ex["gold"].items()}
    got = extract_links(ex["answer"], ex["claims"], judge)
    if got is None:
        failed += 1; fn += sum(len(v) for v in gold.values()); continue
    exact += got == gold
    ge = {(c, p) for c, ps in gold.items() for p in ps}
    pe = {(c, p) for c, ps in got.items() for p in ps}
    tp, fp, fn = tp + len(ge & pe), fp + len(pe - ge), fn + len(ge - pe)
    if got != gold:
        print(f"  LINKS WRONG: {ex['answer']}\n    gold={gold} got={got}")
m = len(data["links"])
p, r = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
print(f"LINK EXTRACTION: exact-match {exact}/{m}; edge precision={p:.2f} recall={r:.2f}; parse failures={failed}")
