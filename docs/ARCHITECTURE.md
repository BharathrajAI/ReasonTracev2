# Architecture

```mermaid
flowchart TD
    Q[Question + memories<br/>with supersession links] --> V[Memory views<br/>full / none / drop-i / only-i / placebo]
    V -->|each view| APP[Application under audit<br/>text in, text out]
    APP --> ANS[Answers per view]
    A0[Original answer] --> DEC[Claim decomposition<br/>judge LLM, JSON]
    DEC --> FIL[Deterministic filter<br/>first person, memory-system, pronouns]
    FIL --> GRD[Grounding check]
    GRD --> EFF[Per-claim effects<br/>necessary / sufficient / survives none]
    ANS --> EFF
    EFF --> CLS[Diagnosis classifier]
    SUP[Supersession links] --> CLS
    CLS -->|survives all memory| CON[Contradiction check vs memories]
    CON --> KG[Open-world KG verification<br/>supported / contradicted / unverified]
    KG --> OUT[Claim diagnoses]
    CLS --> OUT
    OUT --> LNK[Reasoning links + step validity]
    LNK --> PRO[Propagation to conclusions]
    PRO --> REP[Audit report: dashboard / CLI / API]
```

* **Black-box:** the only access to the application is `ask(prompt) -> text`.
* **Interventions (2M+3 views for M memories):** answers are shared by all claims, so application calls do not grow with the number of claims.
* **Judge:** one local LLM answers YES/NO or JSON questions; malformed output becomes UNKNOWN, never a silent default.
* **Cost:** about 7 application + 16-18 judge requests per case (logical, cache-independent).
