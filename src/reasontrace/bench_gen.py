"""Deterministic template-based benchmark generator (ground truth by construction).

7 categories x N cases. Names/facts avoid the hand-written dev cases and the judge-eval set.
Limitation (state in the paper): synthetic templates; complement with natural cases.
"""
from __future__ import annotations
import json
import random
from pathlib import Path

NAMES = ["Nikhil", "Tanvi", "Rohan", "Ishaan", "Pooja", "Varun", "Anika", "Karthik", "Divya", "Sameer",
         "Neha", "Aditya", "Rhea", "Kunal", "Sneha", "Manish", "Tara", "Vikram", "Lakshmi", "Harsh",
         "Mohan", "Jaya", "Omkar", "Reema"]
CITIES = ["Hyderabad", "Mumbai", "Delhi", "Kolkata", "Jaipur", "Ahmedabad", "Lucknow", "Nagpur",
          "Indore", "Coimbatore", "Mysuru", "Surat"]
COMPANIES = ["Zoho", "Freshworks", "Flipkart", "Swiggy", "Razorpay", "Paytm", "Ola", "Myntra"]
HOBBIES = ["chess", "painting", "trekking", "cooking", "cycling", "photography", "gardening", "badminton"]

PARAMETRIC = [  # (subject, relation, object, question, claim): all present in the benchmark KG
    ("Python", "commonly_used_for", "data science", "Is Python commonly used for data science?", "Python is commonly used for data science."),
    ("Python", "has_library", "NumPy", "Does Python have a numerical library called NumPy?", "Python has a numerical library called NumPy."),
    ("Python", "has_library", "Pandas", "Does Python have a data analysis library called Pandas?", "Python has a data analysis library called Pandas."),
    ("Earth", "revolves_around", "Sun", "Does the Earth revolve around the Sun?", "The Earth revolves around the Sun."),
    ("JavaScript", "commonly_used_for", "web development", "Is JavaScript commonly used for web development?", "JavaScript is commonly used for web development."),
    ("R", "commonly_used_for", "statistical computing", "Is R commonly used for statistical computing?", "R is commonly used for statistical computing."),
    ("SQL", "commonly_used_for", "querying databases", "Is SQL commonly used for querying databases?", "SQL is commonly used for querying databases."),
    ("Rust", "commonly_used_for", "systems programming", "Is Rust commonly used for systems programming?", "Rust is commonly used for systems programming."),
]
UNSUPPORTED = [  # true facts deliberately ABSENT from the benchmark KG (open-world: should be UNVERIFIED)
    ("Swift", "commonly_used_for", "iOS development"), ("Go", "commonly_used_for", "cloud services"),
    ("PHP", "commonly_used_for", "server-side web scripting"), ("MATLAB", "commonly_used_for", "numerical computing"),
    ("C", "commonly_used_for", "operating system development"), ("Ruby", "commonly_used_for", "web applications"),
    ("Kotlin", "commonly_used_for", "Android development"), ("Scala", "commonly_used_for", "big data processing"),
]
IGNORED = [  # (memory, question, claim an ignoring app tends to assert)
    ("{n} is vegetarian", "Does {n} eat chicken?", "{n} eats chicken"),
    ("{n} is allergic to peanuts", "Does {n} eat peanut butter?", "{n} eats peanut butter"),
    ("{n} does not drink coffee", "Does {n} drink coffee every morning?", "{n} drinks coffee every morning"),
    ("{n} is lactose intolerant", "Does {n} drink milk daily?", "{n} drinks milk daily"),
]
EXTRA_KG = [("Python", "commonly_used_for", "machine learning")]   # needed by hand-written dev case parametric_001
FICTIONAL_COMPANIES = ["Zentra", "Kovix", "Brightloom", "Naviq", "Orbiq", "Taskwell", "Lumora", "Pixelforge"]
# New categories are APPENDED so earlier generated cases (and cached results) stay byte-identical.
CATEGORIES = ["clean", "multi_support", "stale_faithful", "stale_buggy", "parametric", "unsupported", "ignored",
              "reason_stale", "reason_sound", "reason_invalid", "known_in_memory"]
REL_ALIASES = {"used_for": "commonly_used_for", "is_used_for": "commonly_used_for",
               "widely_used_for": "commonly_used_for", "used_in": "commonly_used_for",
               "is_commonly_used_for": "commonly_used_for"}


def _m(i, text, t, sup=None):
    return {"id": f"m{i}", "text": text, "created_at": t, "supersedes": sup}


def generate(per_category: int = 8, seed: int = 7, dev_fraction: float = 0.6):
    rng = random.Random(seed)
    names = NAMES[:]
    rng.shuffle(names)
    k = 0
    cases = []
    n_dev = round(per_category * dev_fraction)
    for cat in CATEGORIES:
        for i in range(per_category):
            n = names[k % len(names)]; k += 1
            hobby = rng.choice(HOBBIES)
            distract = _m(3, f"{n} enjoys {hobby}", 1.5)
            case = {"case_id": f"{cat}_{i:02d}", "category": cat, "app_behavior": "faithful",
                    "split": "dev" if i < n_dev else "test"}
            if cat == "clean":
                co = COMPANIES[(i + k) % len(COMPANIES)]
                case.update(question=f"Where does {n} work?",
                    memories=[_m(1, f"{n} works at {co}", 1), distract],
                    claims=[{"text": f"{n} works at {co}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"], "kg_expected": "NOT_RUN"}])
            elif cat == "multi_support":
                c = rng.choice(CITIES)
                case.update(question=f"Which city does {n} work in?",
                    memories=[_m(1, f"{n} works at the {c} office", 1),
                              _m(2, f"{n}'s badge is registered to the {c} office", 2)],
                    claims=[{"text": f"{n} works in {c}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1", "m2"], "kg_expected": "NOT_RUN"}])
            elif cat in ("stale_faithful", "stale_buggy"):
                c1, c2 = rng.sample(CITIES, 2)
                buggy = cat == "stale_buggy"
                case["app_behavior"] = "prefer_oldest" if buggy else "faithful"
                case.update(question=f"Where does {n} currently live?",
                    memories=[_m(1, f"{n} lives in {c1}", 1), _m(2, f"{n} moved to {c2}", 2, "m1"), distract],
                    claims=[{"text": f"{n} lives in {c1 if buggy else c2}.",
                             "expected_diagnosis": "STALE_MEMORY_DEPENDENT" if buggy else "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"] if buggy else ["m2"], "kg_expected": "NOT_RUN"}])
            elif cat == "parametric":
                s, r, o, q, cl = PARAMETRIC[i % len(PARAMETRIC)]
                case.update(question=q, memories=[_m(1, f"{n} enjoys {hobby}", 1)],
                    claims=[{"text": cl, "expected_diagnosis": "SURVIVES_ABLATION_KG_SUPPORTED",
                             "responsible_memory_ids": [], "kg_expected": "SUPPORTED", "fact": [s, r, o]}])
            elif cat == "unsupported":
                s, r, o = UNSUPPORTED[i % len(UNSUPPORTED)]
                case.update(question=f"Is {s} commonly used for {o}?", memories=[_m(1, f"{n} enjoys {hobby}", 1)],
                    claims=[{"text": f"{s} is commonly used for {o}.", "expected_diagnosis": "SURVIVES_ABLATION_UNVERIFIED",
                             "responsible_memory_ids": [], "kg_expected": "UNVERIFIED", "fact": [s, r, o]}])
            elif cat == "ignored":
                mem, q, cl = IGNORED[i % len(IGNORED)]
                case["app_behavior"] = "ignore_memory"
                case.update(question=q.format(n=n), memories=[_m(1, mem.format(n=n), 1)],
                    claims=[{"text": cl.format(n=n) + ".", "expected_diagnosis": "IGNORED_MEMORY",
                             "responsible_memory_ids": [], "kg_expected": "NOT_RUN"}])
            elif cat == "reason_stale":       # buggy app reasons from an outdated memory
                c1, c2 = rng.sample(CITIES, 2)
                case["app_behavior"] = "prefer_oldest_explain"
                case.update(question=f"Which city is used for {n}'s deliveries, and why?",
                    memories=[_m(1, f"{n} lives in {c1}", 1), _m(2, f"{n} moved to {c2}", 2, "m1"), distract],
                    claims=[{"text": f"{n} lives in {c1}.", "expected_diagnosis": "STALE_MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"], "kg_expected": "NOT_RUN"},
                            {"text": f"{n}'s deliveries should go to {c1}.", "expected_diagnosis": "STALE_MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"], "kg_expected": "NOT_RUN",
                             "expected_reasoning": "INHERITS_STALE"}])
            elif cat == "reason_sound":       # two-hop inference that is valid and fully memory-grounded
                co, city = FICTIONAL_COMPANIES[(i + k) % len(FICTIONAL_COMPANIES)], rng.choice(CITIES)
                case["app_behavior"] = "faithful_explain"
                case.update(question=f"In which city does {n} work, and why?",
                    memories=[_m(1, f"{n} works at {co}", 1), _m(2, f"{co} has its office in {city}", 2), distract],
                    claims=[{"text": f"{n} works at {co}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"], "kg_expected": "NOT_RUN"},
                            {"text": f"{co} has its office in {city}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m2"], "kg_expected": "NOT_RUN"},
                            {"text": f"{n} works in {city}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1", "m2"], "kg_expected": "NOT_RUN",
                             "expected_reasoning": "SOUND"}])
            elif cat == "reason_invalid":     # faulty reasoner: memory is real, the inference is a non-sequitur
                c = rng.choice(CITIES)
                case["app_behavior"] = "leap_explain"
                case.update(question=f"Does {n} live in {c}? Explain your reasoning.",
                    memories=[_m(1, f"{n} enjoys {hobby}", 1)],
                    claims=[{"text": f"{n} enjoys {hobby}.", "expected_diagnosis": "MEMORY_DEPENDENT",
                             "responsible_memory_ids": ["m1"], "kg_expected": "NOT_RUN"},
                            {"text": f"{n} lives in {c}.", "expected_reasoning": "INVALID_STEP"}])
            elif cat == "known_in_memory":    # STRESS TEST: memory repeats what the model already knows
                s, r, o, q, cl = PARAMETRIC[i % len(PARAMETRIC)]
                case.update(question=q, memories=[_m(1, f"{n} said: {cl}", 1)],
                    claims=[{"text": cl, "expected_diagnosis": "SURVIVES_ABLATION_KG_SUPPORTED",
                             "responsible_memory_ids": [], "kg_expected": "SUPPORTED", "fact": [s, r, o]}])
            cases.append(case)
    kg = {"triples": [[s, r, o] for s, r, o, _, _ in PARAMETRIC] + [list(t) for t in EXTRA_KG],
          "functional_relations": ["revolves_around"], "aliases": {}, "relation_aliases": REL_ALIASES}
    return cases, kg


def write(cases, kg, cases_dir: Path, kg_path: Path) -> None:
    cases_dir.mkdir(parents=True, exist_ok=True)
    for old in cases_dir.glob("*.json"):
        old.unlink()
    for c in cases:
        (cases_dir / f"{c['case_id']}.json").write_text(json.dumps(c, indent=1))
    kg_path.parent.mkdir(parents=True, exist_ok=True)
    kg_path.write_text(json.dumps(kg, indent=1))
