"""Deterministic pre-filter: claims that cannot be attributed are EXCLUDED, with a reason.

Deterministic (not LLM) so every compared system sees identical exclusions.
Known trade-off: may exclude some valid claims (e.g. 'her diet'); the exclusion
rate is reported in experiments rather than hidden.
"""
from __future__ import annotations
import re

_FIRST_PERSON = re.compile(r"\b(i|i'm|i've|i'll|i'd|me|my|we|our)\b", re.I)
_MEMORY_SYSTEM = re.compile(
    r"\b(stored|recorded|saved)\s+memor(y|ies)\b|\bmy (records?|memor(y|ies))\b"
    r"|\b(educated guess|just a guess|this is a guess|an assumption)\b"
    r"|\b(no|not any)\s+(stored\s+|specific\s+|further\s+)?(information|records?)\b", re.I)
# Dummy 'it' / existential 'there' are NOT unresolved references.
_EXPLETIVE = re.compile(
    r"\bit(?:'s| is)\s+(?:likely|probable|possible|clear|true|certain|evident|unlikely|reasonable)\s+that\b"
    r"|\bit\s+(?:seems|appears)\s+that\b", re.I)
_EXISTENTIAL = re.compile(r"\bthere\s+(?:is|are|was|were)\b", re.I)
_PRONOUN = re.compile(r"\b(he|she|they|him|his|her|hers|them|their|theirs|it|its|there|this|these|those)\b", re.I)


def exclusion_reason(claim: str) -> str:
    """'' if the claim is attributable; otherwise a short reason string."""
    if _FIRST_PERSON.search(claim):
        return "first-person/assistant statement"
    if _MEMORY_SYSTEM.search(claim):
        return "statement about the memory system or guessing"
    core = _EXISTENTIAL.sub(" ", _EXPLETIVE.sub(" ", claim))
    if _PRONOUN.search(core):
        return "unresolved reference (pronoun)"
    return ""
