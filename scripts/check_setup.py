"""Check that this machine is ready:  python scripts/check_setup.py"""
import sys, importlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))

ok = True
def line(good, msg):
    global ok
    ok = ok and good
    print(("[ OK ] " if good else "[FAIL] ") + msg)

for mod in ("ollama", "yaml", "networkx", "numpy", "fastapi", "streamlit", "pandas"):
    try:
        importlib.import_module(mod); line(True, f"python package: {mod}")
    except ImportError:
        line(False, f"python package missing: {mod}   ->  pip install -r requirements.txt")

from reasontrace.config import load_config
cfg = load_config()
needed = {cfg.app_model, cfg.judge_model, cfg.embed_model}
try:
    import ollama
    have = {m.model for m in ollama.list().models}
    for m in sorted(needed):
        hit = any(h == m or h.startswith(m + ":") or h.split(":")[0] == m.split(":")[0] and ":" not in m for h in have)
        line(hit, f"Ollama model {m}" + ("" if hit else f"   ->  ollama pull {m}"))
except Exception as e:
    line(False, f"cannot reach Ollama ({type(e).__name__}). Start the Ollama app. Cached benchmark cases still work without it.")

cache = ROOT / cfg.cache_path
line(cache.exists(), f"LLM cache {cache.name}" + (f" ({cache.stat().st_size / 1e6:.1f} MB): benchmark presets will be instant"
     if cache.exists() else ": absent, so every audit calls the models (about 5 min per case on a CPU laptop)"))
for p in ("data/kg/bench_kg.json", "data/benchmark/generated", "experiments/results/freeze.json"):
    line((ROOT / p).exists(), p)
print("\nReady." if ok else "\nFix the [FAIL] items above.")
