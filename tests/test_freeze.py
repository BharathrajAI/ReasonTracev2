import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from reasontrace.freeze import check_freeze, compute_hashes, write_freeze


def _project(tmp_path):
    (tmp_path / "src/pkg").mkdir(parents=True)
    (tmp_path / "src/pkg/a.py").write_text("x = 1\n")
    (tmp_path / "configs").mkdir(); (tmp_path / "configs/default.yaml").write_text("seed: 1\n")
    (tmp_path / "data/benchmark/cases").mkdir(parents=True); (tmp_path / "data/benchmark/cases/c.json").write_text("{}")
    return tmp_path


def test_no_freeze_means_not_ok(tmp_path):
    ok, _, changed = check_freeze(_project(tmp_path))
    assert not ok and "no freeze" in changed[0]


def test_freeze_detects_any_change(tmp_path):
    root = _project(tmp_path)
    d = write_freeze(root, "9.9", "t")
    assert check_freeze(root)[:2] == (True, d)
    (root / "src/pkg/a.py").write_text("x = 2\n")                       # code edited
    ok, _, changed = check_freeze(root)
    assert not ok and changed == ["src/pkg/a.py"]
    write_freeze(root, "9.9")
    (root / "data/benchmark/cases/new.json").write_text("{}")           # benchmark case added
    assert check_freeze(root)[2] == ["data/benchmark/cases/new.json"]


def test_results_and_caches_are_not_part_of_the_freeze(tmp_path):
    root = _project(tmp_path)
    write_freeze(root, "9.9")
    (root / "experiments/results").mkdir(parents=True, exist_ok=True)
    (root / "experiments/results/eval.json").write_text("{}")
    (root / ".cache").mkdir(); (root / ".cache/x.db").write_text("x")
    assert check_freeze(root)[0]
    assert "src/pkg/a.py" in compute_hashes(root)
