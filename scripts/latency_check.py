"""Why is each call slow?   python scripts/latency_check.py
Uncached calls, reports wall time, generated tokens and hidden-thinking text per call type."""
import sys, time, uuid
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from reasontrace.config import load_config
from reasontrace.llm import OllamaClient

cfg = load_config()
app = OllamaClient(cfg.app_model, cfg.temperature, cfg.seed, cache_path=None)
judge = OllamaClient(cfg.judge_model, cfg.temperature, cfg.seed, cache_path=None)

def probe(label, client, prompt, json_mode=False, reps=2):
    for i in range(reps):
        t0, k0, s0, th0 = time.perf_counter(), client.tokens, client.seconds, client.thinking_chars
        out = client.ask(prompt + f"\n(nonce {uuid.uuid4().hex[:6]})", json_mode=json_mode)
        print(f"{label:<22} run{i+1}: wall {time.perf_counter()-t0:5.1f}s | model {client.seconds-s0:5.1f}s | "
              f"tokens {client.tokens-k0:4d} | thinking chars {client.thinking_chars-th0:5d} | output: {out[:60]!r}")

probe(f"APP {cfg.app_model}", app, "You are an assistant. Memories: Asha works in Pune. Question: Where does Asha work? Answer in one sentence.")
probe(f"JUDGE yes/no", judge, "Does the ANSWER assert the CLAIM? CLAIM: Asha works in Pune. ANSWER: Asha works in Pune. Reply with exactly one word: YES or NO.")
probe(f"JUDGE json", judge, 'Break into atomic claims. Answer: Asha works in Pune and likes chess. Return ONLY JSON: {"claims": ["..."]}', json_mode=True)
print("\nIf 'tokens' for the yes/no probe is much larger than ~3, or 'thinking chars' > 0, the judge is generating hidden text.")
print("Also run `ollama ps` in another terminal DURING this script and look at the PROCESSOR column.")
