"""
RELEASE HEADER
Purpose : Qwen3-8B condition table over seeds: claims, unsupported, rate and
          rank violations, mean +- SD over seeds (clips summed); LaTeX body.
Inputs  : pipeline_results_seeds.json
Outputs : printed table + LaTeX
Run     : python seed_stats.py
Paper   : Condition table (Table 3, mean +- SD over seeds).
------------------------------------------------------------------------
Condition table over several generation seeds: for each condition, the
claims, unsupported claims, unsupported rate and rank violations summed over
the clips, as mean and standard deviation across seeds.

Usage: python seed_stats.py
"""
import json, statistics
from collections import defaultdict
from build_condition_table import categorize

runs = json.load(open("pipeline_results_seeds.json"))
seeds = sorted({r["seed"] for r in runs})
conds = ["template", "unconstrained", "structured", "verified", "full"]
per = defaultdict(lambda: defaultdict(lambda: {"claims": 0, "unsupp": 0, "rank": 0}))
for r in runs:
    # the template is deterministic and was run once; count it for every seed
    # The template was run once; count it under every seed so all conditions have 5 values.
    for s in (seeds if r["condition"] == "template" else [r["seed"]]):
        d = per[r["condition"]][s]
        d["claims"] += r["n_claims"]
        d["unsupp"] += len(r["fails"])
        d["rank"] += sum(1 for f in r["fails"] if categorize(f["reason"]) == "rank_violation")

def ms(xs):
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else 0.0)

print(f"seeds: {seeds}\n")
print(f"{'condition':14s} {'claims':>14s} {'unsupported':>14s} {'rate %':>14s} {'rank viol.':>14s}")
rows = []
for c in conds:
    vals = [per[c][s] for s in seeds if s in per[c]]
    if not vals:
        continue
    cl = ms([v["claims"] for v in vals]); un = ms([v["unsupp"] for v in vals])
    rt = ms([100 * v["unsupp"] / v["claims"] if v["claims"] else 0 for v in vals]); rk = ms([v["rank"] for v in vals])
    print(f"{c:14s} {cl[0]:7.1f} ± {cl[1]:4.1f} {un[0]:7.1f} ± {un[1]:4.1f} {rt[0]:7.1f} ± {rt[1]:4.1f} {rk[0]:7.1f} ± {rk[1]:4.1f}")
    rows.append((c, cl, un, rt, rk))
print("\nLaTeX table body:")
print("\\begin{tabular}{lrrrr}\n\\toprule\nCondition & Claims & Unsupported & Rate (\\%) & Rank violations \\\\\n\\midrule")
for c, cl, un, rt, rk in rows:
    f = lambda m: f"{m[0]:.1f} $\\pm$ {m[1]:.1f}"
    print(f"{c.capitalize()} & {f(cl)} & {f(un)} & {f(rt)} & {f(rk)} \\\\")
print("\\bottomrule\n\\end{tabular}")
