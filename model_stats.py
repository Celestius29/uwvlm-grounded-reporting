"""
RELEASE HEADER
Purpose : Three-model condition table: claims, unsupported claims, rate and
          error groups per model and condition, mean +- SD over seeds (both
          clips summed per seed), every run re-verified; LaTeX body included.
Inputs  : pipeline_results_seeds.json (Qwen), pipeline_results_models.json (Mistral, Llama)
Outputs : printed table + LaTeX
Run     : python model_stats.py
Paper   : Multi-model table.
------------------------------------------------------------------------
Condition table per generator model: mean +- SD over seeds, both clips
summed. Qwen3-8B runs are read from pipeline_results_seeds.json, other
models from pipeline_results_models.json. Every run is re-verified with the
current parser and verifier against its stored evidence record.

Usage: python model_stats.py
"""
import json, statistics as st
from collections import defaultdict
from claim_parser import parse_report
from claim_schema import verify_report
from build_condition_table import categorize
from reverify_saved import evidence_from_json

CONDS = ["unconstrained", "structured", "verified", "full"]
# Error categories grouped into the table's columns (hard failures vs soft warnings).
GROUPS = {"rank": {"rank_violation"},
          "numeric": {"count_error", "frame_count_error", "stat_error", "unlisted_species", "confidence_error"},
          "family": {"wrong_family"},
          "cite": {"missing_citation"}, "hedge": {"missing_hedge"}, "name": {"common_name"}}

runs = []
for r in json.load(open("pipeline_results_seeds.json")):
    if r["condition"] != "template":
        runs.append(dict(r, model="qwen3-8b"))
try:
    runs += json.load(open("pipeline_results_models.json"))
except FileNotFoundError:
    pass

per = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))   # (model, cond) -> seed -> key
other = defaultdict(int)
for r in runs:
    ev = evidence_from_json(r["evidence"])
    claims = parse_report(r["report"], ev)
    res = verify_report(claims, ev)
    d = per[(r["model"], r["condition"])][r["seed"]]
    d["claims"] += len(claims)
    for x in res:
        if x.supported:
            continue
        d["unsupp"] += 1
        c = categorize(x.reason)
        g = next((g for g, cs in GROUPS.items() if c in cs), None)
        if g:
            d[g] += 1
        else:
            other[c] += 1

def ms(xs):
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)

models = sorted({m for m, _ in per}, key=lambda m: (m != "qwen3-8b", m))
cols = ["claims", "unsupp", "rate", "rank", "numeric", "family", "cite", "hedge", "name"]
print(f"{'model':14s} {'condition':14s} " + " ".join(f"{c:>12s}" for c in cols) + "   seeds")
rows = []
for m in models:
    for c in CONDS:
        seeds = per[(m, c)]
        if not seeds:
            continue
        vals = {k: ms([seeds[s][k] for s in seeds]) for k in cols if k != "rate"}
        # Rate per seed = unsupported / claims over both clips, then mean +- SD over seeds.
        vals["rate"] = ms([100 * seeds[s]["unsupp"] / seeds[s]["claims"] if seeds[s]["claims"] else 0 for s in seeds])
        print(f"{m:14s} {c:14s} " + " ".join(f"{vals[k][0]:6.1f}±{vals[k][1]:4.1f}" for k in cols) + f"   {len(seeds)}")
        rows.append((m, c, vals, len(seeds)))
if other:
    print("\n!! failures outside the groups:", dict(other))

print("\nLaTeX table body:")
print("\\begin{tabular}{llrrrrrrrr}\n\\toprule")
print(" & & & & \\multicolumn{3}{c}{Hard failures} & \\multicolumn{3}{c}{Soft warnings} \\\\")
print("\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}")
print("Model & Condition & Unsupp. & Rate (\\%) & Rank & Numeric & Family & Cite & Hedge & Name \\\\\n\\midrule")
last = None
for m, c, v, n in rows:
    if last and m != last:
        print("\\midrule")
    f = lambda k: f"{v[k][0]:.1f}$\\pm${v[k][1]:.1f}"
    print(f"{m if m != last else ''} & {c.capitalize()} & " + " & ".join(f(k) for k in cols if k != "claims") + " \\\\")
    last = m
print("\\bottomrule\n\\end{tabular}")
