"""
RELEASE HEADER
Purpose : Make the seed-42 runs of pipeline_results_seeds.json the canonical
          pipeline_results.json, which the case-study figures, the appendix and
          the condition table read.
Inputs  : pipeline_results_seeds.json
Outputs : pipeline_results.json (old file kept as pipeline_results_before_fix.json)
Run     : python promote_seed42.py      (after run_seeds.py)
Paper   : Case studies, Figure 2, appendix tables (seed-42 reports).
------------------------------------------------------------------------
Make the seed-42 runs the canonical pipeline_results.json (the file every
figure, table and appendix script reads). The old file is kept as
pipeline_results_before_fix.json. Reports, for each clip and condition,
whether the new report text is identical to the old one.

Usage: python promote_seed42.py
"""
import json, os, shutil

seeds = json.load(open("pipeline_results_seeds.json"))
new = [r for r in seeds if r["seed"] == 42]
if os.path.exists("pipeline_results.json") and not os.path.exists("pipeline_results_before_fix.json"):
    shutil.copy("pipeline_results.json", "pipeline_results_before_fix.json")
old = {(r["video"], r["condition"]): r["report"]
       for r in json.load(open("pipeline_results_before_fix.json"))} if os.path.exists("pipeline_results_before_fix.json") else {}
for r in new:
    key = (r["video"], r["condition"])
    status = "no old run" if key not in old else ("IDENTICAL" if old[key] == r["report"] else "changed")
    print(f"{r['video']:20s} {r['condition']:14s} {status}")
# Same entries without the seed field.
canon = [{k: v for k, v in r.items() if k != "seed"} for r in new]
json.dump(canon, open("pipeline_results.json", "w"), indent=2)
print(f"\nwrote pipeline_results.json ({len(canon)} entries); old file kept as pipeline_results_before_fix.json")
