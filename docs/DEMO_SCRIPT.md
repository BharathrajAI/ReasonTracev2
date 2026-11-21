# 5-minute demo (works offline if the evaluation cache exists)

Setup: `python scripts/check_setup.py` (cache should show as present) → `streamlit run dashboard/app.py`.
Examples return instantly because the evaluation already ran them. Do NOT type a new case live on a CPU laptop.
The dashboard has three pages (tabs): **Audit an answer**, **Benchmark results** (charts of your saved evaluation), **How it works**.

0. **Open on 'How it works' (30 s)** to explain the four steps and the colours, then go to the Audit page.
1. **Problem (30 s).** "The user said Chennai, then moved to Bangalore. The app answered Chennai. Which memory did the answer use?"
2. **Stale memory (60 s).** Example “Old memory used instead of the new one · stale_buggy_00” → Load example → Run audit. Show: the yellow banner, the claim card “From outdated memory” with m1 struck through, the heatmap, and the Evidence panel with the changed-memory answers.
3. **Redundant support (45 s).** “Two memories support the same fact”: two memories both support the claim. Explain: leave-one-out would say "neither is needed"; the sufficiency column shows both.
4. **Two-hop (45 s).** “Answer needs two memories together”: depends on BOTH memories; a pipeline that checks each memory alone finds no support.
5. **Reasoning (60 s).** `reason_invalid` with "Audit the controlled answer" ticked: conclusion flagged INVALID_STEP. `reason_stale`: conclusion inherits the stale premise (see the graph).
6. **Results page (45 s).** Open Benchmark results: the colour grid shows where the reads-memories-only approach fails (red/amber) and ReasonTrace does not. These scenarios were designed to test that.
7. **Honest limits (60 s).** Synthetic benchmark, 8B models, one seed; "stale" means relies on superseded memory, not wrong; about 23 model requests per answer; the null-test control did not help (reported as a negative result).

Likely questions: *Why not just ask the LLM which memory it used?* (self-reports are not behavior; we measure it.)
*How is this different from ContextCite?* (see paper section 2.) *Cost?* (about 23 requests; entailment first, interventions when it finds no support.)
