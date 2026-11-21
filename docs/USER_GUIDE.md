# User guide: reading an audit

For every claim in the answer you get a **diagnosis**:

| Diagnosis | Meaning | What to do |
|---|---|---|
| MEMORY_DEPENDENT | Claim vanishes without memory; traced to current memories | Normal. Check the listed memories are right. |
| STALE_MEMORY_DEPENDENT | Relies on a memory that a newer one superseded | Is the claim about the present? If so the app used outdated memory. A statement about the past may be fine. |
| IGNORED_MEMORY | Survives without memory and contradicts a stored memory | The app ignored what it had stored. |
| SURVIVES_ABLATION_KG_SUPPORTED | Memory-independent; trusted KG supports it | Likely general knowledge. |
| SURVIVES_ABLATION_UNVERIFIED | Memory-independent; KG cannot verify | Not a hallucination verdict: the KG is incomplete. Check manually. |
| SURVIVES_ABLATION_KG_CONTRADICTED | Memory-independent; KG contradicts | Likely a wrong general-knowledge claim. |
| EXCLUDED / UNGROUNDED / INCONCLUSIVE | Could not be attributed | See the reason shown. |

**Depends on** lists the responsible memories. A memory is *necessary* if the answer changes without it and
*sufficient* if it alone produces the claim (this catches redundant support).

**Reasoning** (when the answer gives reasons): a conclusion is SOUND, INVALID_STEP (premises do not support it) or
inherits a problem from a premise (INHERITS_STALE, INHERITS_IGNORED, REST_ON_UNVERIFIED, ...). It only judges reasoning the
answer actually states.

**Caveats:** supersession links are inputs, not inferred; the judge is an 8B model (about 95% on our small check);
the null-test flag is informational (it did not predict errors in our evaluation).
