"""python scripts/generate_benchmark.py [per_category] [seed]  -> data/benchmark/generated + data/kg/bench_kg.json"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reasontrace.bench_gen import generate, write

per = int(sys.argv[1]) if len(sys.argv) > 1 else 8
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7
cases, kg = generate(per, seed)
write(cases, kg, ROOT / "data/benchmark/generated", ROOT / "data/kg/bench_kg.json")
print(f"wrote {len(cases)} cases (seed={seed})")
