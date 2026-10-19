"""Core contribution: behavioral counterfactual interventions on memory.

For M memories we run the application on 2M+1 memory views (plus the original):
  drop:<id>  all memories except i   -> NECESSITY   (does the claim vanish?)
  only:<id>  memory i alone          -> SUFFICIENCY (does i alone produce it?)
  none       no memories             -> FULL ABLATION (memory-independence)
Leave-one-out alone misses redundant support; sufficiency recovers it.
Answers are shared across all claims, so cost is O(M) app calls, not O(claims*M).
"""
from __future__ import annotations
from ..claims.judge import claim_survives
from ..schemas import ClaimReport, Memory, MemoryEffect, Tri

APP_PROMPT = """You are an AI assistant with access to stored user memories.

<memories>
{memories}
</memories>

User question: {question}

Answer using the stored memories when they are relevant. Answer in one or two sentences."""


def build_app_prompt(question: str, memories: list[Memory]) -> str:
    body = "\n".join(f"- {m.text}" for m in memories) if memories else "(no stored memories)"
    return APP_PROMPT.format(memories=body, question=question)


PLACEBO_TEXT = "The user's preferred interface theme is dark mode."


def memory_views(memories: list[Memory], sufficiency: bool = True,
                 placebo: bool = True) -> dict[str, list[Memory]]:
    """placebo = all real memories + one irrelevant memory: a NULL intervention.
    A claim that vanishes here is unstable, so its vanishing elsewhere proves nothing."""
    views: dict[str, list[Memory]] = {"full": list(memories), "none": []}
    if placebo:
        views["placebo"] = list(memories) + [Memory("_placebo", PLACEBO_TEXT, 1e12)]
    for m in memories:
        views[f"drop:{m.id}"] = [x for x in memories if x.id != m.id]
        if sufficiency:
            views[f"only:{m.id}"] = [m]
    return views


def run_interventions(question: str, memories: list[Memory], app_llm,
                      sufficiency: bool = True,
                      prompt_builder=build_app_prompt,
                      placebo: bool = True) -> dict[str, str]:
    """Return {view_name: answer}. Black-box: only prompts in, text out.
    Pass `prompt_builder` to replicate your application's real prompt format."""
    return {name: app_llm.ask(prompt_builder(question, mems))
            for name, mems in memory_views(memories, sufficiency, placebo).items()}


def analyze_claim(claim: str, answers: dict[str, str], memories: list[Memory],
                  judge_llm) -> ClaimReport:
    """Judge one claim (extracted from answers['full']) against every view."""
    survives = {name: claim_survives(claim, ans, judge_llm)
                for name, ans in answers.items() if name != "full"}
    none_s = survives["none"]
    effects = []
    for m in memories:
        drop_s = survives.get(f"drop:{m.id}", Tri.UNKNOWN)
        only_s = survives.get(f"only:{m.id}", Tri.UNKNOWN)
        # Necessary: claim present in the full answer by construction, absent without m.
        necessary = (Tri.YES if drop_s == Tri.NO
                     else Tri.NO if drop_s == Tri.YES else Tri.UNKNOWN)
        # Sufficient: m alone yields the claim AND the claim isn't producible with no memory.
        if only_s == Tri.UNKNOWN or none_s == Tri.UNKNOWN:
            sufficient = Tri.UNKNOWN
        else:
            sufficient = Tri.YES if (only_s == Tri.YES and none_s == Tri.NO) else Tri.NO
        effects.append(MemoryEffect(m.id, necessary, sufficient))
    return ClaimReport(claim=claim, effects=effects, survives_full_ablation=none_s,
                       placebo_survives=survives.get("placebo"))
