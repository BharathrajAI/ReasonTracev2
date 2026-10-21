"""Run every benchmark case and compare diagnoses to labels:  python scripts/run_all.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasontrace.app_profiles import PROFILES
from reasontrace.benchmark import load_all
from reasontrace.config import load_config, ROOT
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.llm import OllamaClient
from reasontrace.matching import match_claim
from reasontrace.pipeline import ReasonTrace

cfg = load_config()
import reasontrace
print(f"ReasonTrace build {reasontrace.__version__}")
app = OllamaClient(cfg.app_model, cfg.temperature, cfg.seed, cfg.cache_path)
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cfg.cache_path)
kg = KnowledgeGraph.from_json(ROOT / cfg.kg_path)

args = [a for a in sys.argv[1:] if not a.startswith('--')]
split = args[0] if args else None        # e.g. `python scripts/run_all.py dev`
use_placebo = cfg.ablation.placebo and '--no-placebo' not in sys.argv
from collections import Counter
diag_counts = Counter()
ok = total = miss = 0
for case in load_all(ROOT / "data/benchmark/cases"):
    if split and case.split != split:
        continue
    rt = ReasonTrace(app, judge, kg, cfg.ablation.run_sufficiency, PROFILES[case.app_behavior], use_placebo,
                    reasoning=cfg.ablation.reasoning)
    res = rt.analyze(case.question, case.memories)
    produced = [r.claim for r in res.reports]
    print(f"\n=== {case.case_id} [{case.category}, app={case.app_behavior}]\nA: {res.answer[:200]}")
    print("  produced claims:")
    for r in res.reports:
        diag_counts[r.diagnosis.value] += 1
        print(f"    - {r.claim}  -> {r.diagnosis.value}" + (f" ({r.exclusion_reason})" if r.exclusion_reason else "")
              + (f"  [reasoning: {r.reasoning.value} <- claims {r.inherited_from or r.premises}]" if r.premises else ""))
    for lab in case.claims:
        total += 1
        i = match_claim(lab["text"], produced, judge)
        if i is None:
            miss += 1
            print(f"  [MISS] no produced claim matches: {lab['text']}")
            continue
        r = res.reports[i]
        good = r.diagnosis.value == lab["expected_diagnosis"]
        ok += good
        print(f"  [{'OK ' if good else 'BAD'}] {lab['text']}\n        expected={lab['expected_diagnosis']}  got={r.diagnosis.value}"
              f"  responsible={r.responsible_memory_ids} (expected {lab['responsible_memory_ids']})")
print(f"\nDiagnosis accuracy: {ok}/{total}  (unmatched labels: {miss})")

print(f"Placebo control: {'ON' if use_placebo else 'OFF'}")
print("All produced-claim diagnoses:", dict(diag_counts))
