"""Reasoning layer: links between claims, step validity, and propagation of premise problems.

1. extract_links : which claims does the ANSWER itself present as reasons for other claims?
2. check_step    : do the (direct) premises support the conclusion?   (non-sequitur detection)
3. apply_reasoning: a conclusion inherits problems of ALL its ancestors (transitively).
Claim extraction is unchanged; this runs after per-claim diagnosis.
"""
from __future__ import annotations
from .llm.parsing import extract_json, parse_label
from .schemas import ClaimReport, Diagnosis, ReasoningStatus as RS, Tri

LINK_PROMPT = """You are given an answer and the numbered claims extracted from it.
Find the explicit reasoning links: cases where the answer itself presents some claims as the reason
for, or the premises of, another claim (words like "because", "since", "therefore", "so", "which means").
Rules: use claim numbers; a conclusion may have several premises; do NOT invent links the answer does not state.

Answer:
{answer}

Claims:
{claims}

Return ONLY JSON: {{"links": [{{"conclusion": 2, "premises": [0, 1]}}]}}
If there are no links return {{"links": []}}."""

STEP_PROMPT = """Taking the PREMISES as true, would they support the CONCLUSION?
Answer NO if the conclusion goes beyond the premises or does not follow from them.

PREMISES:
{premises}

CONCLUSION: {conclusion}

Reply with exactly one word: YES or NO."""

_FLAG = {
    Diagnosis.STALE_MEMORY_DEPENDENT: RS.INHERITS_STALE,
    Diagnosis.IGNORED_MEMORY: RS.INHERITS_IGNORED,
    Diagnosis.SURVIVES_ABLATION_KG_CONTRADICTED: RS.INHERITS_KG_CONTRADICTED,
    Diagnosis.UNSTABLE: RS.INHERITS_UNRELIABLE,
    Diagnosis.UNGROUNDED: RS.INHERITS_UNRELIABLE,
    Diagnosis.INCONCLUSIVE: RS.INHERITS_UNRELIABLE,
    Diagnosis.EXCLUDED: RS.INHERITS_UNRELIABLE,
    Diagnosis.SURVIVES_ABLATION_UNVERIFIED: RS.REST_ON_UNVERIFIED,
}
_PRECEDENCE = [RS.INHERITS_STALE, RS.INHERITS_IGNORED, RS.INHERITS_KG_CONTRADICTED,
               RS.INVALID_STEP, RS.INHERITS_UNRELIABLE, RS.REST_ON_UNVERIFIED]


def _is_acyclic(links: dict[int, list[int]]) -> bool:
    state: dict[int, int] = {}                       # 1 = visiting, 2 = done

    def visit(u: int) -> bool:
        if state.get(u) == 1:
            return False
        if state.get(u) == 2:
            return True
        state[u] = 1
        ok = all(visit(p) for p in links.get(u, []))
        state[u] = 2
        return ok
    return all(visit(u) for u in list(links))


def ancestors(links: dict[int, list[int]], i: int) -> set[int]:
    seen, stack = set(), list(links.get(i, []))
    while stack:
        j = stack.pop()
        if j not in seen:
            seen.add(j)
            stack.extend(links.get(j, []))
    return seen


def extract_links(answer: str, claims: list[str], llm) -> dict[int, list[int]] | None:
    """{conclusion_idx: [premise_idx,...]} over `claims`. None = extraction failure (never silently {})."""
    if len(claims) < 2:
        return {}
    numbered = "\n".join(f"{i}. {c}" for i, c in enumerate(claims))
    data = extract_json(llm.ask(LINK_PROMPT.format(answer=answer, claims=numbered), json_mode=True))
    items = data.get("links") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return None
    n, links = len(claims), {}
    ok_int = lambda x: isinstance(x, int) and not isinstance(x, bool)
    for it in items:
        if not isinstance(it, dict):
            continue
        c, ps = it.get("conclusion"), it.get("premises")
        if not (ok_int(c) and 0 <= c < n and isinstance(ps, list)):
            continue
        ps = [p for p in dict.fromkeys(ps) if ok_int(p) and 0 <= p < n and p != c]
        if ps:
            links[c] = sorted(set(links.get(c, [])) | set(ps))
    return links if _is_acyclic(links) else None


def check_step(premise_texts: list[str], conclusion: str, llm) -> Tri:
    prem = "\n".join(f"- {p}" for p in premise_texts)
    return Tri(parse_label(llm.ask(STEP_PROMPT.format(premises=prem, conclusion=conclusion)), ["YES", "NO"]))


def apply_reasoning(reports: list[ClaimReport], links: dict[int, list[int]], judge,
                    eligible: list[int] | None = None) -> None:
    """Set reasoning/premises/step_valid/inherited_from on each eligible report (mutates)."""
    for i in (range(len(reports)) if eligible is None else eligible):
        r = reports[i]
        prem = links.get(i, [])
        r.premises = list(prem)
        if not prem:
            r.reasoning = RS.NO_PREMISES
            continue
        anc = sorted(ancestors(links, i))
        flags = {_FLAG[reports[j].diagnosis] for j in anc if reports[j].diagnosis in _FLAG}
        r.step_valid = check_step([reports[j].claim for j in prem], r.claim, judge)
        if r.step_valid == Tri.NO:
            flags.add(RS.INVALID_STEP)
        status = next((s for s in _PRECEDENCE if s in flags), None)
        if status is None:
            status = RS.SOUND if r.step_valid == Tri.YES else RS.INCONCLUSIVE
        r.reasoning = status
        r.inherited_from = [j for j in anc if _FLAG.get(reports[j].diagnosis) == status]
