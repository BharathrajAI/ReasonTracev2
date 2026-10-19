"""Show WHY a case got its diagnosis:  python scripts/debug_case.py ignored_001_buggy_app"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasontrace.app_profiles import PROFILES
from reasontrace.benchmark import load_case
from reasontrace.config import load_config, ROOT
from reasontrace.diagnosis.contradiction import PROMPT as CPROMPT
from reasontrace.claims.judge import claim_survives
from reasontrace.knowledge.kg import KnowledgeGraph, claim_to_triples
from reasontrace.llm import OllamaClient
from reasontrace.pipeline import ReasonTrace
from reasontrace.schemas import Tri

cfg = load_config()
import reasontrace
print(f"ReasonTrace build {reasontrace.__version__}")
app = OllamaClient(cfg.app_model, cfg.temperature, cfg.seed, cfg.cache_path)
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cfg.cache_path)
kg = KnowledgeGraph.from_json(ROOT / cfg.kg_path)
case = load_case(ROOT / "data/benchmark/cases" / f"{sys.argv[1]}.json")
res = ReasonTrace(app, judge, kg, cfg.ablation.run_sufficiency, PROFILES[case.app_behavior]).analyze(
    case.question, case.memories)

print("ANSWERS BY VIEW:")
for name, ans in res.answers_by_view.items():
    print(f"  [{name}] {ans}")
print("\nKG relations:", kg.relations())
for r in res.reports:
    print(f"\n--- CLAIM: {r.claim}\n    diagnosis={r.diagnosis.value} survives_full_ablation={r.survives_full_ablation.value}")
    print("    judge verdict per view:", {n: claim_survives(r.claim, a, judge).value for n, a in res.answers_by_view.items()})
    if r.survives_full_ablation == Tri.YES:
        for m in case.memories:
            raw = judge.ask(CPROMPT.format(claim=r.claim, memory=m.text))
            print(f"    contradiction vs [{m.text}] raw judge output: {raw!r}")
        print("    extracted triples:", claim_to_triples(r.claim, judge, kg.relations()))
