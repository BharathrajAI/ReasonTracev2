"""Freeze guard: hash everything that defines the system and the benchmark, then refuse to run the TEST
split if any of it changed. A mechanical protection for the dev/test protocol (not a security feature)."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path

PATTERNS = ["src/**/*.py", "experiments/metrics.py", "configs/*.yaml", "data/kg/*.json",
            "data/benchmark/**/*.json", "data/benchmark/**/*.md"]
FREEZE_FILE = "experiments/results/freeze.json"


def compute_hashes(root: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for pat in PATTERNS:
        for p in sorted(root.glob(pat)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def digest(hashes: dict[str, str]) -> str:
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def write_freeze(root: Path, version: str, note: str = "") -> str:
    h = compute_hashes(root)
    (root / FREEZE_FILE).parent.mkdir(parents=True, exist_ok=True)
    (root / FREEZE_FILE).write_text(json.dumps({"version": version, "note": note, "digest": digest(h), "files": h}, indent=1))
    return digest(h)


def check_freeze(root: Path) -> tuple[bool, str, list[str]]:
    """(ok, current digest, changed/added/removed files). ok=False also when no freeze exists."""
    cur = compute_hashes(root)
    f = root / FREEZE_FILE
    if not f.exists():
        return False, digest(cur), ["<no freeze recorded: run scripts/freeze.py>"]
    old = json.loads(f.read_text())["files"]
    changed = sorted({k for k in set(old) | set(cur) if old.get(k) != cur.get(k)})
    return not changed, digest(cur), changed
