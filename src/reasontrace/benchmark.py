"""Load labeled benchmark cases from data/benchmark/cases/*.json."""
from __future__ import annotations
import json
from pathlib import Path
from .schemas import BenchmarkCase, Memory


def load_case(path: str | Path) -> BenchmarkCase:
    d = json.loads(Path(path).read_text())
    mems = [Memory(m["id"], m["text"], m.get("created_at", 0.0), m.get("supersedes"))
            for m in d["memories"]]
    return BenchmarkCase(d["case_id"], d["category"], d["question"], mems, d["claims"],
                         d.get("app_behavior", "faithful"), d.get("split", "dev"))


def load_all(folder: str | Path) -> list[BenchmarkCase]:
    return [load_case(p) for p in sorted(Path(folder).glob("*.json"))]
