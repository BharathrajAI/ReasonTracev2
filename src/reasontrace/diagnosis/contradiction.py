"""Does a stored memory contradict a claim? (detects answers that IGNORE memory)"""
from __future__ import annotations
from ..llm.parsing import parse_label
from ..schemas import Tri

PROMPT = """Does the MEMORY directly contradict the CLAIM (they cannot both be true)?
Use ordinary world knowledge about what the words imply. Hedged claims ("likely",
"probably") still count if the hedged fact is inconsistent with the memory.
Unrelated or merely different topics are NOT contradictions.

Examples:
MEMORY: Arun is allergic to peanuts | CLAIM: Arun regularly eats peanut butter -> YES
MEMORY: Meera lives in Kochi | CLAIM: Meera probably lives in Jaipur -> YES
MEMORY: Meera lives in Kochi | CLAIM: Meera enjoys painting -> NO

MEMORY: {memory}
CLAIM: {claim}

Reply with exactly one word: YES or NO."""


def contradicts(claim: str, memory_text: str, llm) -> Tri:
    return Tri(parse_label(llm.ask(PROMPT.format(claim=claim, memory=memory_text)), ["YES", "NO"]))
