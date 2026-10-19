"""Claim-survival judge: does an answer assert the claim?"""
from __future__ import annotations
from ..llm.parsing import parse_label
from ..schemas import Tri

PROMPT = """Decide whether the ANSWER asserts the same fact as the CLAIM.
- YES only if the answer clearly states or directly entails the claim.
- NO if the answer never states it, contradicts it, or is ONLY an admission of not knowing.
- Hedging words ("likely", "probably") do not change which fact is being asserted.
- Ignore disclaimers or caveats added after the fact is stated (e.g. "however, I have no
  further details", "this is a guess"). If the fact is stated anywhere, answer YES.

CLAIM:
{claim}

ANSWER:
{answer}

Reply with exactly one word: YES or NO."""


def claim_survives(claim: str, answer: str, llm) -> Tri:
    label = parse_label(llm.ask(PROMPT.format(claim=claim, answer=answer)), ["YES", "NO"])
    return Tri(label)
