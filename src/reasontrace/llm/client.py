"""LLM access: deterministic, cached, call-counted.

Caching makes experiments reproducible and cheap to re-run; the call counter
feeds the cost analysis (extra LLM calls) required by the paper.
"""
from __future__ import annotations
import hashlib
import sqlite3
from pathlib import Path
from typing import Protocol


class LLMClient(Protocol):
    calls: int
    def ask(self, prompt: str, *, json_mode: bool = False) -> str: ...


class _Cache:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")

    def get(self, k: str):
        row = self.db.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def set(self, k: str, v: str):
        self.db.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
        self.db.commit()


class OllamaClient:
    def __init__(self, model: str, temperature: float = 0.0, seed: int = 42,
                 cache_path: str | None = ".cache/llm_cache.db"):
        self.model, self.temperature, self.seed = model, temperature, seed
        self.cache = _Cache(cache_path) if cache_path else None
        self.calls = 0          # uncached calls only (depends on cache state)
        self.requests = 0       # ALL asks incl. cache hits = cache-independent cost
        self.tokens = 0         # generated tokens over REAL calls (eval_count)
        self.seconds = 0.0      # model time over REAL calls
        self.thinking_chars = 0 # hidden reasoning text returned by the server (should be 0)
        self.cache_hits = 0

    def ask(self, prompt: str, *, json_mode: bool = False) -> str:
        self.requests += 1
        key = hashlib.sha256(
            f"{self.model}|{self.temperature}|{self.seed}|{json_mode}|{prompt}".encode()
        ).hexdigest()
        if self.cache and (hit := self.cache.get(key)) is not None:
            self.cache_hits += 1
            return hit
        from ollama import chat  # lazy import so tests run without ollama
        resp = chat(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": self.temperature, "seed": self.seed},
            format="json" if json_mode else None,
            think=False,
            keep_alive="30m",
        )
        self.calls += 1
        self.tokens += getattr(resp, "eval_count", 0) or 0
        self.seconds += (getattr(resp, "total_duration", 0) or 0) / 1e9
        self.thinking_chars += len(getattr(resp.message, "thinking", None) or "")
        out = resp.message.content or ""
        if self.cache:
            self.cache.set(key, out)
        return out
