# Related work: verification log (checked Oct 19, 2026)

Method: opened each arXiv/venue page and compared against the claims in the earlier plan.
**Caveat: I read abstracts only.** Any statement about what a paper does NOT do must be
confirmed by reading the full paper before it goes into your manuscript.

| # | Paper | Venue / ID | Status | Closeness to ReasonTrace |
|---|-------|-----------|--------|--------------------------|
| 1 | MemAudit: Post-hoc Auditing of Poisoned Agent Memory via Causal Attribution and Structural Anomaly Detection | arXiv 2605.23723 (May 2026) | verified | VERY HIGH: counterfactual memory influence score, post-hoc. Focus: poisoning (MINJA). |
| 2 | MemTrace: Tracing and Attributing Errors in LLM Memory Systems | arXiv 2605.28732 (v4 Oct 2026) | verified | High: memory-pipeline error attribution via executable memory-evolution graphs. |
| 3 | STALE: Can LLM Agents Know When Their Memories Are No Longer Valid? | arXiv 2605.06527 | verified | High: 400 implicit-conflict scenarios, 1,200 queries; candidate evaluation data. |
| 4 | When Memory Updates but Behavior Does Not (StateAuditor) | arXiv 2608.01619 | verified | High: audits stored state -> draft; verifies provenance and chronology, "not semantic supersession". |
| 5 | Probing for Knowledge Attribution in LLMs | arXiv 2602.22787 (v3 Sep 2026) | verified | High (concept): hidden-state probes, contextual vs internal knowledge. White-box. |
| 6 | Leveraging LLM Parametric Knowledge for Fact Checking without Retrieval (INTRA) | arXiv 2603.05471 | verified | Medium: internal-representation fact checking. White-box. |
| 7 | VoG: Enhancing LLM Reasoning through Stepwise Verification on Knowledge Graphs | ICLR 2026 | verified | Medium: KG verification at generation time. (Author list not retrieved: fill in refs.bib.) |
| 8 | ReTrace: Interactive Visualizations for Reasoning Traces of LRMs | arXiv 2511.11187 (cs.HC) | verified | Low: visualization / user study. |
| 9 | From Local to Global: A Graph RAG Approach to Query-Focused Summarization | arXiv 2404.16130 (2024) | verified | Low: KG as retrieval index, not verification reference. |
| 10 | From Agent Traces to Trust: Evidence Tracing and Execution Provenance in LLM Agents | arXiv 2606.04990 (v5 Sep 2026) | verified | Broad: survey; establishes provenance as a research framing. |

## Added (not in the original plan): verified
| Paper | Venue / ID | Why it matters |
|-------|-----------|----------------|
| **ContextCite: Attributing Model Generation to Context** (Cohen-Wang, Shah, Georgiev, Madry) | NeurIPS 2024, arXiv 2409.00729 | **Closest prior art not in the plan.** Context attribution by ablating context parts to find what *led a model to generate a particular statement*. |
| FActScore (Min et al.) | EMNLP 2023, arXiv 2305.14251 | Atomic facts as the unit of evaluation; justifies claim decomposition. |
| LongMemEval (Wu et al.) | ICLR 2025, arXiv 2410.10813 | Benchmark incl. a *knowledge updates* ability: natural-data complement to the synthetic benchmark. |

## What this changes in the novelty claim
1. **ContextCite already does ablation-based, statement-level attribution.** "Claim-level counterfactual
   ablation" is therefore NOT novel by itself. It must be cited prominently and differentiated honestly.
2. Defensible differences (confirm against the full ContextCite paper before writing):
   - **Black-box, text-only:** ContextCite fits a surrogate on the model's output probabilities (a secondary
     summary says logit-scaled probabilities: verify in the paper). ReasonTrace needs only generated text.
   - **Necessity + sufficiency + full ablation** on *persistent memories*, which handles redundant support.
   - **Null (placebo) intervention** to separate memory influence from instability of the answer/judge.
   - **Supersession-aware stale diagnosis** and an **ignored-memory** diagnosis.
   - **KG verification** of claims that survive ablation (open-world: supported / contradicted / unverified).
   - A labeled benchmark with ground-truth memory dependencies.
3. StateAuditor itself says it verifies "provenance and chronology, not semantic supersession": our
   benchmark relies on explicit `supersedes` links; real systems may not have them (state as a limitation).
4. MemAudit overlaps most on the causal-memory-audit idea; its focus is poisoning. Read the full paper to
   check whether it attributes at claim level or tests sufficiency before you finalize the differentiation.
