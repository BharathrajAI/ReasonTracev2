"""Smoke test with real models:  python scripts/run_case.py data/benchmark/cases/stale_001.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from reasontrace.benchmark import load_case
from reasontrace.config import load_config, ROOT
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.llm import OllamaClient
from reasontrace.pipeline import ReasonTrace

cfg = load_config()
app = OllamaClient(cfg.app_model, cfg.temperature, cfg.seed, cfg.cache_path)
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cfg.cache_path)
rt = ReasonTrace(app, judge, KnowledgeGraph.from_json(ROOT / cfg.kg_path),
                 sufficiency=cfg.ablation.run_sufficiency)

case = load_case(sys.argv[1])
res = rt.analyze(case.question, case.memories)
print(f"Q: {case.question}\nA: {res.answer}\n(app views={res.app_views}, real app calls={res.app_calls}, real judge calls={res.judge_calls})")
for r in res.reports:
    print(f"\nClaim: {r.claim}\n  diagnosis: {r.diagnosis.value}\n  responsible: {r.responsible_memory_ids}"
          f"\n  full-ablation survives: {r.survives_full_ablation.value}  kg: {r.kg_status.value}")
    for e in r.effects:
        print(f"    {e.memory_id}: necessary={e.necessary.value} sufficient={e.sufficient.value}")
