"""
RELEASE HEADER
Purpose : Qwen3-8B unsupported claims per error category and condition, mean
          +- SD over seeds; LaTeX body.
Inputs  : pipeline_results_seeds.json
Outputs : printed table + LaTeX
Run     : python seed_categories.py
Paper   : Error-category breakdown per condition.
------------------------------------------------------------------------
Unsupported claims by error category, per condition, as mean and standard
deviation over generation seeds (summed over clips within each seed).
Reads pipeline_results_seeds.json.

Usage: python seed_categories.py
"""
import json, statistics
from collections import defaultdict
from build_condition_table import categorize

runs = json.load(open("pipeline_results_seeds.json"))
seeds = sorted({r["seed"] for r in runs})
conds = ["template", "unconstrained", "structured", "verified", "full"]
counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))   # cond -> seed -> cat -> n
cats = set()
for r in runs:
    for s in (seeds if r["condition"] == "template" else [r["seed"]]):
        # Touch the entry so seeds with zero failures still count as a value of 0.
        counts[r["condition"]][s]["_any"] += 0
        for f in r["fails"]:
            c = categorize(f["reason"]); cats.add(c)
            counts[r["condition"]][s][c] += 1
cats = sorted(cats)

def ms(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)

print(f"seeds: {seeds}  (values: mean ± SD per seed, both clips summed)\n")
print(f"{'condition':14s} " + " ".join(f"{c[:14]:>15s}" for c in cats))
rows = []
for cond in conds:
    vals = {c: ms([counts[cond][s][c] for s in seeds]) for c in cats}
    print(f"{cond:14s} " + " ".join(f"{vals[c][0]:7.1f} ± {vals[c][1]:4.1f}" for c in cats))
    rows.append((cond, vals))
print("\nLaTeX table body:")
print("\\begin{tabular}{l" + "r" * len(cats) + "}\n\\toprule")
print("Condition & " + " & ".join(c.replace("_", " ").title() for c in cats) + " \\\\\n\\midrule")
for cond, vals in rows:
    print(cond.capitalize() + " & " + " & ".join(f"{vals[c][0]:.1f} $\\pm$ {vals[c][1]:.1f}" for c in cats) + " \\\\")
print("\\bottomrule\n\\end{tabular}")
