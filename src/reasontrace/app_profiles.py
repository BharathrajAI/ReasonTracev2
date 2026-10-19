"""Simulated application behaviours, so failure modes can be tested on purpose.

faithful       uses all memories sensibly (default)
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


PROFILES = {"faithful": build_app_prompt, "prefer_oldest": prefer_oldest, "ignore_memory": ignore_memory}
