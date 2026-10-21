"""Central configuration (YAML defaults + env overrides)."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class AblationConfig:
    strategy: str = "full"            # full | candidate | thresholded
    top_k_candidates: int = 3
    run_sufficiency: bool = True
    reasoning: bool = True            # link extraction + step validity + propagation
    placebo: bool = True              # null-intervention control (set False for the ablation study)


@dataclass
class Config:
    app_model: str = "qwen3:8b"
    judge_model: str = "qwen3:8b"
    temperature: float = 0.0
    seed: int = 42
    cache_path: str = ".cache/llm_cache.db"
    kg_path: str = "data/kg/seed_kg.json"
    embed_model: str = "nomic-embed-text"   # ollama pull nomic-embed-text
    ablation: AblationConfig = field(default_factory=AblationConfig)


def load_config(path: str | Path = ROOT / "configs" / "default.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text()) or {}
    abl = AblationConfig(**raw.pop("ablation", {}))
    cfg = Config(ablation=abl, **raw)
    cfg.app_model = os.getenv("RT_APP_MODEL", cfg.app_model)
    cfg.judge_model = os.getenv("RT_JUDGE_MODEL", cfg.judge_model)
    cfg.seed = int(os.getenv("RT_SEED", cfg.seed))
    cfg.cache_path = os.getenv("RT_CACHE_PATH", cfg.cache_path)
    return cfg
