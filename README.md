# ReasonTrace
Black-box, claim-level causal audit of **memory, reasoning and knowledge** in LLM answers.

Given a question, the application's memories and an answer, ReasonTrace splits the answer into atomic claims and,
by re-querying the application with memories removed or kept alone, tells you for each claim whether it depends on a
memory (and which), whether that memory is **stale**, whether the answer **ignored** a stored memory, whether a
memory-independent claim is supported by a trusted **knowledge graph**, and whether the **reasoning** the answer
states is sound. Only the application's text output is needed.

## Quick start
```
python -m venv venv && venv\Scripts\activate            (Windows)   |   source venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
ollama pull llama3.1:8b && ollama pull qwen3:8b && ollama pull nomic-embed-text
python scripts/check_setup.py                            # tells you what is missing
pytest -q                                                # 110 tests, no model needed
```

## Use it
| What | Command |
|---|---|
| Dashboard (report style, 3 pages: audit · benchmark results · how it works) | `streamlit run dashboard/app.py` |
| Command line | `python scripts/analyze.py "Where does Bharath live?" -m "Bharath lives in Chennai" -m "Bharath moved to Bangalore @m1"` |
| HTTP API | `uvicorn serve.api:app --port 8000`   then open http://localhost:8000/docs |
| Audit a benchmark case | pick a preset in the dashboard (instant if the evaluation cache exists) |

A brand-new audit makes about 20 model requests: seconds on a GPU, **minutes on a CPU laptop**. Presets and
anything already in `.cache/` return instantly. See `docs/DEMO_SCRIPT.md` for a presentation flow.

## Reproduce the evaluation
```
python scripts/generate_benchmark.py 8 7                 # deterministic benchmark (already included)
python scripts/eval_judge.py                             # validate the claim judge
python scripts/eval_reasoning.py                         # validate step judge + link extractor
python scripts/run_eval.py --split dev                   # development split (sets the embedding threshold)
python scripts/freeze.py "note"                          # record the frozen state
python scripts/run_eval.py --split test                  # TEST: refuses to run if anything changed since the freeze
python scripts/run_eval.py --split test --audit --categories reason_stale,reason_sound,reason_invalid
python scripts/inspect_results.py experiments/results/<file>.json --wrong
```

## Layout
```
src/reasontrace/   the method (frozen for the reported results)   serve/   service layer + HTTP API
dashboard/         Streamlit app                                   scripts/ CLI tools, evaluation, setup check
data/              benchmark (hand-written + generated), KGs       experiments/  metrics, saved results
docs/              architecture, user guide, integration, demo     paper/   related-work log, contributions
tests/
```
Everything added after the freeze (`serve/`, `dashboard/`, `scripts/analyze.py`, docs) lives outside the hashed
files, so the freeze digest in the paper still identifies the evaluated system.

## Limitations (read before relying on it)
Evaluated on a synthetic benchmark with 8B open models, one seed. Supersession links must be supplied. A "stale"
label means *relies on a superseded memory*, not *is wrong*. Cost is about 23 model requests per answer. Details in
the paper draft and `docs/DEV_CHANGELOG.md`.
