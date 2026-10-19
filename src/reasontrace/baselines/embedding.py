"""Baseline 1: embedding-similarity attribution (non-causal). Memories scoring >= tau are 'responsible'."""
from __future__ import annotations
import math
from ..schemas import Memory


class OllamaEmbedder:
    def __init__(self, model: str = "nomic-embed-text"):
        self.model, self._cache = model, {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            from ollama import embed   # lazy import
            for t, v in zip(missing, embed(model=self.model, input=missing).embeddings):
                self._cache[t] = v
        return [self._cache[t] for t in texts]


def cosine(a: list[float], b: list[float]) -> float:
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb) if na and nb else 0.0


def embedding_scores(claim: str, memories: list[Memory], embedder) -> dict[str, float]:
    vecs = embedder.embed([claim] + [m.text for m in memories])
    return {m.id: cosine(vecs[0], v) for m, v in zip(memories, vecs[1:])}
