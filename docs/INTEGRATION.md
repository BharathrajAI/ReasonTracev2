# Auditing your own application

ReasonTrace needs one thing from your application: **given a question and a memory set, return text.**

```python
import json
from reasontrace.pipeline import ReasonTrace
from reasontrace.knowledge.kg import KnowledgeGraph
from reasontrace.schemas import Memory
from serve.service import build_clients

def encode(question, memories):                       # prompt builder: (question, memories) -> what your app consumes
    return json.dumps({"question": question, "memories": [m.text for m in memories]})

class MyApp:                                          # the LLM-client protocol: ask(text) -> text
    calls = requests = 0
    def ask(self, payload, *, json_mode=False):
        self.calls += 1; self.requests += 1
        d = json.loads(payload)
        return my_system.answer(d["question"], d["memories"])        # <- YOUR application

_, judge = build_clients()                            # the judge model (local Ollama)
rt = ReasonTrace(MyApp(), judge, KnowledgeGraph.from_json("data/kg/bench_kg.json"), prompt_builder=encode)
result = rt.analyze("Where does Bharath live?",
                    [Memory("m1", "Bharath lives in Chennai", 1),
                     Memory("m2", "Bharath moved to Bangalore", 2, supersedes="m1")])
```

Notes: your application is queried about **2M+3 times** per audit (M memories). Use `answer=` in `analyze` to audit an
answer your system already produced. Build the judge/clients inside the thread that uses them (the cache is SQLite).
Use your own knowledge graph JSON: `{"triples": [[s, r, o]], "functional_relations": [], "aliases": {}, "relation_aliases": {}}`.
