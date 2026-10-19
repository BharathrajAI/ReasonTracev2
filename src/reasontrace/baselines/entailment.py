"""Baseline 2: LLM entailment over memories (non-causal). One judge call per (claim, memory)."""
from __future__ import annotations
from ..llm.parsing import parse_label
from ..schemas import Memory, Tri

PROMPT = """Does the MEMORY directly state or imply the CLAIM?

MEMORY: {memory}
CLAIM: {claim}

Reply with exactly one word: YES or NO."""


def supports(claim: str, memory_text: str, llm) -> Tri:
    return Tri(parse_label(llm.ask(PROMPT.format(memory=memory_text, claim=claim)), ["YES", "NO"]))


def supporting_memories(claim: str, memories: list[Memory], llm) -> list[str]:
    return [m.id for m in memories if supports(claim, m.text, llm) == Tri.YES]
