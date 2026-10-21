"""Trusted knowledge graph with OPEN-WORLD verdicts.

SUPPORTED     every claim triple is in the KG
CONTRADICTED  a triple conflicts with a functional relation (same subject+relation, other object)
UNVERIFIED    absence from the KG != falsehood (the KG is incomplete)
NOT_RUN       triple extraction failed (never silently treated as 'hallucinated')
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import networkx as nx
from ..llm.parsing import extract_json
from ..schemas import KGStatus

TRIPLE_PROMPT = """Convert the claim into knowledge-graph triples.
Rules: one triple per factual relationship; use the claim's own entity names;
add nothing new. For the relation, use ONLY one of these names when it fits:
{relations}
If none of them fits, use "other".

Example claim: Python has libraries such as NumPy and Pandas.
Example output: {{"triples": [
  {{"subject": "Python", "relation": "has_library", "object": "NumPy"}},
  {{"subject": "Python", "relation": "has_library", "object": "Pandas"}}]}}

Claim: {claim}
Return ONLY JSON in that format."""


def _norm(x: str) -> str:
    x = re.sub(r"[_\s]+", " ", x.strip().rstrip(".")).lower()
    return re.sub(r"^(the|a|an)\s+", "", x)          # 'The Earth' == 'earth'


def _rel(x: str) -> str:
    return re.sub(r"\s+", "_", x.strip().lower())


class KnowledgeGraph:
    def __init__(self, triples, functional_relations=(), aliases=None, relation_aliases=None):
        self.rel_aliases = {_rel(k): _rel(v) for k, v in (relation_aliases or {}).items()}
        self.aliases = {_norm(k): _norm(v) for k, v in (aliases or {}).items()}
        self.functional = {_rel(r) for r in functional_relations}
        self.graph = nx.MultiDiGraph()
        for s, r, o in triples:
            self.graph.add_edge(self._ent(s), self._ent(o), relation=self._r(r))

    @classmethod
    def from_json(cls, path: str | Path) -> "KnowledgeGraph":
        d = json.loads(Path(path).read_text())
        return cls(d["triples"], d.get("functional_relations", []), d.get("aliases"),
                   d.get("relation_aliases"))

    def _r(self, x: str) -> str:
        r = _rel(x)
        return self.rel_aliases.get(r, r)

    def relations(self) -> list[str]:
        return sorted({d["relation"] for _, _, d in self.graph.edges(data=True)})

    def _ent(self, x: str) -> str:
        n = _norm(x)
        return self.aliases.get(n, n)

    def has(self, s: str, r: str, o: str) -> bool:
        s, o, r = self._ent(s), self._ent(o), self._r(r)
        return s in self.graph and any(
            t == o and d["relation"] == r for _, t, d in self.graph.out_edges(s, data=True))

    def conflicts(self, s: str, r: str, o: str) -> bool:
        s, o, r = self._ent(s), self._ent(o), self._r(r)
        if r not in self.functional or s not in self.graph:
            return False
        return any(d["relation"] == r and t != o for _, t, d in self.graph.out_edges(s, data=True))

    def verify_triples(self, triples: list[tuple[str, str, str]]) -> KGStatus:
        if not triples:
            return KGStatus.UNVERIFIED      # nothing checkable (e.g. subjective claim)
        if any(self.conflicts(*t) for t in triples):
            return KGStatus.CONTRADICTED
        return KGStatus.SUPPORTED if all(self.has(*t) for t in triples) else KGStatus.UNVERIFIED

    def verify_claim(self, claim: str, llm) -> KGStatus:
        triples = claim_to_triples(claim, llm, self.relations())
        return KGStatus.NOT_RUN if triples is None else self.verify_triples(triples)


def claim_to_triples(claim: str, llm, relations=None) -> list[tuple[str, str, str]] | None:
    """LLM triple extraction. None = extraction failure; [] = valid but nothing extractable."""
    data = extract_json(llm.ask(TRIPLE_PROMPT.format(claim=claim, relations=", ".join(relations or ["(any)"])), json_mode=True))
    items = data.get("triples") if isinstance(data, dict) else data
    if not isinstance(items, list):
        return None
    out = []
    for t in items:
        if not (isinstance(t, dict) and all(isinstance(t.get(k), str) and t[k].strip()
                                            for k in ("subject", "relation", "object"))):
            return None
        out.append((t["subject"], t["relation"], t["object"]))
    return out
