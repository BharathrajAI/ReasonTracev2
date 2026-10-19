"""Atomic claim decomposition (single JSON-mode extractor)."""
from __future__ import annotations
from ..llm.parsing import extract_json, ParseError

PROMPT = """You are an atomic claim extraction system.
Break the answer into ALL independently testable factual claims.

Rules:
1. Each claim states exactly one factual proposition.
2. Split compound sentences and "and"-joined facts into separate claims.
3. Split explanations ("because", "since") into separate claims; never keep
   the connective inside a claim.
4. Resolve pronouns so each claim is self-contained.
5. Do not add facts that are not in the answer. Ignore non-factual text.
6. Keep the answer's own wording of each claim, including hedges such as "likely".
7. Do NOT extract statements about the assistant itself, its memories, or its knowledge
   (e.g. "I don't have information", "according to my memories", "this is an assumption").

Example (illustration only):
Answer: Meera moved to Kochi, so she likely lives there. I don't have more details.
Claims: ["Meera moved to Kochi", "Meera likely lives in Kochi"]
(The pronouns are resolved to names; the sentence about the assistant is dropped.)

Answer:
{answer}

Return ONLY JSON: {{"claims": ["claim 1", "claim 2"]}}"""


def decompose(answer: str, llm) -> list[str]:
    """Return atomic claims. Retries once; raises ParseError if still invalid
    (an extraction failure must never look like 'no claims')."""
    for _ in range(2):
        data = extract_json(llm.ask(PROMPT.format(answer=answer), json_mode=True))
        claims = data.get("claims") if isinstance(data, dict) else data
        if isinstance(claims, list) and all(isinstance(c, str) for c in claims):
            return [c.strip() for c in claims if c.strip()]
    raise ParseError("claim decomposition failed after retry")
