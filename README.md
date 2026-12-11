# ReasonTrace
Black-box, claim-level causal audit of **memory, reasoning, and knowledge** in LLM answers.

Given a question, the application's memories, and an answer, ReasonTrace splits the answer into atomic claims and re-queries the application with memories removed or kept alone. For each claim, it determines:
1. **Memory attribution** — whether the claim depends on a memory (and which one(s), via necessity, sufficiency, and full-ablation interventions).
2. **Memory freshness & adherence** — whether it relies on a **superseded (stale)** memory (`STALE_MEMORY_DEPENDENT`) or **ignores/contradicts** a stored memory (`IGNORED_MEMORY`).
3. **Knowledge-graph verification** — whether a memory-independent claim is supported, contradicted, or unverified against a trusted knowledge graph (`SURVIVES_ABLATION_KG_SUPPORTED`, `SURVIVES_ABLATION_KG_CONTRADICTED`, `SURVIVES_ABLATION_UNVERIFIED`).
4. **Stated-reasoning audit** — whether the reasoning stated in the answer is logically valid (`SOUND` vs. `INVALID_STEP`) and whether conclusions inherit stale, ignored, or contradicted premises (`INHERITS_STALE`, `INHERITS_IGNORED`, `INHERITS_KG_CONTRADICTED`).

Only the application's text output is needed.

---

## How it works
1. **Causal interventions** — Re-queries the application under full-memory, leave-one-out, single-memory (sufficiency), no-memory, and null/placebo views.
2. **Claim decomposition & controls** — Splits the answer into atomic claims, filters non-attributable statements (`EXCLUDED`), verifies grounding in the source answer (`UNGROUNDED`), and checks stability (`UNSTABLE`).
3. **Per-claim diagnosis** — Combines intervention outcomes, memory supersession links, contradiction checks, and open-world KG verification.
4. **Reasoning propagation** — Extracts premise-to-conclusion links stated in the answer, checks step validity, and propagates premise diagnoses to conclusions.

---

## Prerequisites
* **Python** >= 3.10
* **Ollama** running locally with the configured models:
  ```bash
  ollama pull llama3.1:8b && ollama pull qwen3:8b && ollama pull nomic-embed-text
  ```
  *(Models and caching can be customized in `configs/default.yaml` or via `.env` from `.env.example`.)*

---

## Quick start
```bash
python -m venv venv && venv\Scripts\activate            # Windows  |  source venv/bin/activate (Mac/Linux)
pip install -r requirements.txt
python scripts/check_setup.py                            # verifies packages, Ollama, and models
pytest -q                                                # 110 unit/integration tests (no model needed)
```

---

## Use it
| Mode | Command | Notes |
|---|---|---|
| **Dashboard** | `streamlit run dashboard/app.py` | 3 pages: Audit an answer · Benchmark results · How it works |
| **CLI** | `python scripts/analyze.py "Where does Bharath live?" -m "Bharath lives in Chennai" -m "Bharath moved to Bangalore @m1"` | Run a single audit from the terminal |
| **HTTP API** | `uvicorn serve.api:app --port 8000` | Interactive docs at `http://localhost:8000/docs` |
| **Preset cases** | Pick a preset in the dashboard | Returns instantly if cached in `.cache/` |

A brand-new audit makes ~20–23 model requests: seconds on a GPU, **minutes on a CPU laptop**. Anything already in `.cache/` returns instantly.

### HTTP API (`serve/api.py`)
* `GET /health` — Returns service status, version, configured models, and available app profiles.
* `POST /audit` — Runs a claim-level audit:
  ```json
  {
    "question": "Where does Bharath live?",
    "memories": [
      {"id": "m1", "text": "Bharath lives in Chennai"},
      {"id": "m2", "text": "Bharath moved to Bangalore", "supersedes": "m1"}
    ]
  }
  ```
  Optional fields: `answer` (audit a provided answer instead of generating one) and `options` (`sufficiency`, `placebo`, `reasoning`, `app_profile`, `kg`). See `docs/INTEGRATION.md` for integrating your own application.

---

## Reproduce the evaluation
```bash
python scripts/generate_benchmark.py 8 7                 # deterministic benchmark (already included)
python scripts/eval_judge.py                             # validate the claim judge
python scripts/eval_reasoning.py                         # validate step judge + link extractor
python scripts/run_eval.py --split dev                   # development split (sets the embedding threshold)
python scripts/freeze.py "note"                          # record the frozen state
python scripts/run_eval.py --split test                  # TEST: refuses to run if anything changed since the freeze
python scripts/run_eval.py --split test --audit --categories reason_stale,reason_sound,reason_invalid
python scripts/inspect_results.py experiments/results/<file>.json --wrong
```

---

## Benchmark & Evaluation Details
* **Benchmark suite (`data/benchmark/`):**
  * **6 hand-written cases** in `data/benchmark/cases/`
  * **88 deterministic generated cases** in `data/benchmark/generated/` (8 cases × 11 categories: `clean`, `ignored`, `known_in_memory`, `multi_support`, `parametric`, `reason_invalid`, `reason_sound`, `reason_stale`, `stale_buggy`, `stale_faithful`, `unsupported`)
  * **Validation sets:** `data/judge_eval.json` (claim judge) and `data/reasoning_eval.json` (step judge + link extractor)
  * **Knowledge graphs:** `data/kg/seed_kg.json` and `data/kg/bench_kg.json`
* **Baselines & Ablations:** Compares against embedding-similarity (`src/reasontrace/baselines/embedding.py`) and LLM-entailment (`src/reasontrace/baselines/entailment.py`) baselines, with configurable ablation flags in `configs/default.yaml` (`strategy`: `full | candidate | thresholded`, `run_sufficiency`, `placebo`, `reasoning`).

---

## Saved Freeze & Results State
* **Frozen version (`experiments/results/freeze.json`):** `v0.5.0` (`"v0.5.0 final"`, SHA-256 digest `f53b55d3de91cf70bd46e54ef69158f969b919a384233ad92183f4802a54822b`). `scripts/run_eval.py --split test` verifies this digest before running the test split.
* **Calibrated embedding threshold (`experiments/results/tau.json`):** `tau = 0.8624` (`0.8623680756676646`), tuned on the dev split.
* **Full evaluation outputs:** Raw `experiments/results/*.json` run outputs are excluded by `.gitignore`. Run `python scripts/run_eval.py --split test` (with Ollama running) to generate local result files, then view them in the Streamlit **Benchmark results** tab or with `python scripts/inspect_results.py`.

---

## Configuration
Defaults live in `configs/default.yaml` (`app_model`, `judge_model`, `embed_model`, `temperature`, `seed`, `kg_path`, and `ablation` flags). You can override key settings via environment variables or a local `.env` file (see `.env.example`):
* `RT_APP_MODEL`
* `RT_JUDGE_MODEL`
* `RT_SEED`
* `RT_CACHE_PATH`

---

## Layout
```text
src/reasontrace/   Core method (frozen for reported results)
serve/             Service layer + FastAPI HTTP service
dashboard/         Streamlit UI (audit, benchmark results, how it works)
scripts/           CLI tools, benchmark generation, evaluation, setup check
data/              Benchmark cases (hand-written + generated) and knowledge graphs
experiments/       Evaluation metrics and saved freeze/threshold results
docs/              Architecture, user guide, integration guide, roadmap
tests/             Unit and integration test suite
configs/           Default YAML configuration
```
Everything added after the freeze (`serve/`, `dashboard/`, `scripts/analyze.py`, `docs/`) lives outside the hashed core files, so the freeze digest in `experiments/results/freeze.json` still identifies the evaluated system.

---

## Documentation
* [Architecture](docs/ARCHITECTURE.md)
* [User Guide](docs/USER_GUIDE.md)
* [Integration Guide](docs/INTEGRATION.md)
* [Roadmap](docs/ROADMAP.md)

---

## Limitations
* Evaluated on a synthetic benchmark with 8B open models and one random seed.
* Memory supersession links (`supersedes`) must be supplied in the input.
* A `STALE_MEMORY_DEPENDENT` label means the claim *relies on a superseded memory*, not necessarily that the fact itself is false.
* Average cost is ~23 model requests per audited answer.
* See [Architecture](docs/ARCHITECTURE.md) and [User Guide](docs/USER_GUIDE.md) for further details.
