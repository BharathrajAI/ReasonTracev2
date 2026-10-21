# Design decisions driven by DEV results (for the methods section; test split untouched)
Every row changed the system AFTER looking at dev output. Report them; do not hide them.

| Ver | Change | Evidence that motivated it |
|-----|--------|----------------------------|
| 0.1 | Strict label parsing; failures become UNKNOWN | silent defaults turned parse errors into "memory-independent" |
| 0.1 | Open-world KG verdicts (supported/contradicted/unverified) | true claims absent from the KG were being called hallucinations |
| 0.1 | Closed relation vocabulary for triple extraction | free-text relation names never matched the KG |
| 0.1 | Contradiction judge prompt: world-knowledge + hedge rule | vegetarian vs "eats chicken" missed |
| 0.1 | Concise-answer prompts | long answers produced spurious "memory-dependent" claims (variance) |
| 0.1 | Grounding check; UNGROUNDED | claims the judge could not find in their own source answer |
| 0.1 | Judge prompt: ignore disclaimers | "I have no further info" caveats made the judge say NO to stated facts |
| 0.1 | Deterministic claim filter (pronouns, first-person, memory-system) | false STALE from the under-specified claim "he currently lives there" |
| 0.1 | Filter: expletive "it's likely that" / existential "there is" allowed | filter excluded a fully specified claim |
| 0.2 | Bidirectional label matching | one-way matching paired "moved to X" with "currently lives in X" |
| 0.4 | Placebo: veto -> recorded flag (veto kept as `placebo_veto` variant) | veto abstained on ~1/3 of correct claims; flag caught 0 errors on dev |
| 0.4 | Wording of reason_stale question (no "we") | "We should use X" excluded as first-person |
| 0.4.1 | Filter: possessive pronoun allowed after a name | "...as part of his regular diet" excluded |
| 0.4.1 | KG: strip leading articles | "The Earth" != "earth" for every system |
| 0.4.1 | Embeddings batched after the run | one model swap per case (~20 s each, CPU-only machine) |
| 0.4.2 | Reasoning metric restricted to premise-complete answers (reporting only) | gold SOUND assumed the app states both premises; some answers are elliptical |
| (note) | Earlier hypothesis REJECTED: link extraction was not the bottleneck | the pronoun filter removed premises ("...its office...", "...her residence...") so <2 claims reached the extractor |
| 0.4.3 | `--audit` mode for reason_* (controlled answers; app views still cached) | end-to-end reasoning cases confounded by app phrasing: only 5/15 premise-complete, stale premises never matched |

Embedding threshold tau: choose ONCE on the full dev split (run_eval without --categories/--limit); the
final test run only LOADS it.
