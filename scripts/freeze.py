"""Record the frozen state BEFORE the first test run:  python scripts/freeze.py "note"
Then `git add -A && git commit -m "freeze" && git tag freeze-v1`."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import reasontrace
from reasontrace.freeze import write_freeze, compute_hashes

d = write_freeze(ROOT, reasontrace.__version__, sys.argv[1] if len(sys.argv) > 1 else "")
print(f"Frozen ReasonTrace {reasontrace.__version__}: {len(compute_hashes(ROOT))} files, digest {d[:16]}...")
print("Next: git add -A && git commit -m 'freeze' && git tag freeze-v1   (then run the test split ONCE)")
