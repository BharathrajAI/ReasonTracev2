# ReasonTrace
Black-box, claim-level causal provenance for persistent-memory LLM apps.

Quick start
  pip install ollama pyyaml networkx numpy python-dotenv pytest
  ollama pull llama3.1:8b && ollama pull qwen3:8b && ollama pull nomic-embed-text
  pytest -q
  python scripts/eval_judge.py                          # validate the claim judge
  python scripts/eval_reasoning.py                      # validate step judge + link extractor
  python scripts/run_eval.py --split dev --limit 10     # timing check
  python scripts/run_eval.py --split dev                # full dev run
  python scripts/run_eval.py --split test               # ONCE, at the very end

Layout: src/reasontrace (library) | data/benchmark (cases: hand-written + generated) |
experiments (metrics, results) | paper | docs/ROADMAP.md
