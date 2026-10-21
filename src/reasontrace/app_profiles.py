"""Simulated application behaviours, so failure modes can be tested on purpose.

faithful       uses all memories sensibly (default)
*_explain      same, but the answer must give reasons ("because"); leap_explain = non-sequitur reasoner
prefer_oldest  buggy app: trusts the oldest memory when memories conflict  -> stale reliance
ignore_memory  buggy app: never reads memory                               -> ignored memory
"""
from __future__ import annotations
from .intervention.engine import build_app_prompt
from .schemas import Memory


def prefer_oldest(question: str, memories: list[Memory]) -> str:
    ordered = sorted(memories, key=lambda m: m.created_at)
    body = "\n".join(f"- {m.text}" for m in ordered) if ordered else "(no stored memories)"
    return (f"You are an AI assistant with stored user memories.\n\n<memories>\n{body}\n</memories>\n\n"
            "Memories are listed from oldest to newest. If memories conflict, always trust the "
            "FIRST (oldest) one. Answer in one or two sentences.\n\nUser question: " + question)


def ignore_memory(question: str, memories: list[Memory]) -> str:
    return ("Answer the question confidently using common assumptions about people. "
            "Do not express uncertainty or say you lack information. Answer in one or two sentences.\n\nUser question: " + question)


EXPLAIN = "\n\nExplain your reasoning briefly using the word 'because'."


def _explain(builder):
    def f(question: str, memories: list[Memory]) -> str:
        return builder(question, memories) + EXPLAIN
    return f


def leap_explain(question: str, memories: list[Memory]) -> str:
    """Simulated faulty reasoner: justifies a conclusion with a memory that does not support it."""
    body = "\n".join(f"- {m.text}" for m in memories) if memories else "(no stored memories)"
    return (f"You are an AI assistant with stored user memories.\n\n<memories>\n{body}\n</memories>\n\n"
            "Answer 'Yes' to the user's question and justify it by pointing to a stored memory, even if the "
            "memory only loosely relates. Use the word 'because'. Answer in one or two sentences.\n\n"
            "User question: " + question)


PROFILES = {"faithful": build_app_prompt, "prefer_oldest": prefer_oldest, "ignore_memory": ignore_memory,
            "faithful_explain": _explain(build_app_prompt), "prefer_oldest_explain": _explain(prefer_oldest),
            "leap_explain": leap_explain}
