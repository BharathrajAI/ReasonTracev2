# Hand-written natural cases (optional but strongly recommended for the paper)
One JSON file per case, same schema as data/benchmark/SCHEMA.md. Write messy, realistic memories (several facts,
paraphrases, noise). RULES: (1) the question must FORCE the labeled claim; (2) label from the memories ALONE,
before running any model; (3) set "split": "test" for cases you will not tune on; (4) have a second person
label a subset independently and report agreement (Cohen's kappa). Add cases BEFORE running scripts/freeze.py.
