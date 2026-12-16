# Evidence-Grounded Language Generation Under Perceptual Uncertainty

Code for the paper *Evidence-Grounded Language Generation Under Perceptual Uncertainty* (Nilanjan Mitra and Sunita V. Dhavale, DIAT Pune).

The system turns underwater reef-survey video into a written survey report:

1. A YOLO26s detector trained on FathomNet reef classes finds fish, and a BoT-SORT tracker follows them across frames.
2. A structured **evidence record** is built from the tracks. Classes the detector is unsure about (mean confidence below a threshold θ) are reported only at their WoRMS family ("taxonomic backoff").
3. A language model (Qwen3-8B, Mistral-7B-Instruct-v0.3 or Llama-3.1-8B-Instruct) writes the report from that record under four prompt conditions.
4. A frozen rule-based **verifier** checks every claim in the report against the record.

This repository holds the code needed to:

- **(a)** retrain the detector;
- **(b)** reproduce the paper's results: evidence records, reports, verification, evaluation and figures.

Every script starts with a header (Purpose, Inputs, Outputs, Run, Paper). Non-obvious blocks have short `#` comments. Apart from those comments, every script is unchanged from the version used for the paper; each file's syntax tree was checked to be identical to the original.

**Keep the scripts in one folder and run them from it.** They import each other (for example `from claim_parser import ...`) and use paths relative to the working folder.

**Data and weights:**
- Videos are not redistributed; see SEAMAP-SA and FWC FIM.
- Detector weights: [yolo26s_fathomnet_gfisher.pt](https://github.com/Celestius29/uwvlm-grounded-reporting/releases/download/v1.0.0/yolo26s_fathomnet_gfisher.pt) (release v1.0.0). Save it as `runs/detect/runs_ablation/yolo26s/weights/best.pt`.

## 1. Setup

- **Python:** 3.12 (the paper runs used 3.12.5 on Windows 11, CUDA 12.8).
- **GPU:** a CUDA GPU with at least ~24 GB of memory. The paper used an RTX 6000 Ada (48 GB).
- **Packages:**
  ```
  pip install -r requirements.txt
  ```
  The versions are pinned. Install the torch build that matches your CUDA version from pytorch.org first.
- **Generator models (not included):**
  - Qwen3-8B: download into a local folder `qwen3-8b/` (`MODEL_PATH` in `generate_report.py`).
  - `mistralai/Mistral-7B-Instruct-v0.3`: loads from Hugging Face.
  - `meta-llama/Llama-3.1-8B-Instruct`: loads from Hugging Face, and needs approved Meta access (`huggingface-cli login`).
- **Videos (not included):** `pilot_clip.mp4` (Clip A) and `clip3_fwc.mp4` (Clip B). Videos are not redistributed; see SEAMAP-SA and FWC FIM. Put them in this folder under these names.

## 2. Run order

### Step 1. Dataset

The paper's exact split is recommended, because FathomNet changes over time:

```
python -c "import zipfile; zipfile.ZipFile('fathomnet_reef/labels.zip').extractall('fathomnet_reef')"
python fetch_images.py          # downloads the images listed in fathomnet_reef/{train,val}_urls.json
```

To build the dataset from scratch instead (the result depends on FathomNet's current contents):

```
python fathomnet_pull.py audit
python fathomnet_pull.py manifest --min-boxes 3000
python curate_fixed.py --write
python fetch_images.py
python reconcile_images.py
python worms_backoff.py         # fathomnet_reef/worms_taxonomy.json (the paper's copy is included)
```

### Step 2. Train and evaluate the detector

```
python ablation.py --archs yolo26s.pt
```

- **Output:** `runs/detect/runs_ablation/yolo26s/weights/best.pt`, which is the path `evidence_bridge.py` reads.
- **Validation metrics:** written to `ablation_results.json`.
- **Settings:** `configs/yolo26s_args.yaml` holds the exact Ultralytics settings of the paper run: 30 epochs, patience 5, imgsz 1280, batch 32, seed 0, deterministic.
- **Detector comparison:** run `python ablation.py` with no arguments to repeat the full comparison.
- **Dataset path:** `fathomnet_reef/data.yaml` uses the relative path `fathomnet_reef`, so run from this folder. If Ultralytics can't find the dataset, put an absolute path there.

### Step 3. Evidence records and reports

```
python run_seeds.py pilot_clip.mp4 clip3_fwc.mp4 --seeds 42 1 2 3 4     # Qwen3-8B -> pipeline_results_seeds.json
python promote_seed42.py                                                # seed-42 subset -> pipeline_results.json (figures)
python run_models.py pilot_clip.mp4 clip3_fwc.mp4 --model mistralai/Mistral-7B-Instruct-v0.3 --name mistral-7b-v0.3
python run_models.py pilot_clip.mp4 clip3_fwc.mp4 --model meta-llama/Llama-3.1-8B-Instruct --name llama3.1-8b
python theta_sweep.py pilot_clip.mp4 clip3_fwc.mp4                      # backoff-threshold sweep
python sample_variance.py pilot_clip.mp4 clip3_fwc.mp4 --n 3
```

- **Evidence:** `evidence_bridge.py` runs the detector and the BoT-SORT tracker, and builds the evidence record with taxonomic backoff at theta = 0.55.
- **Decoding:** temperature 0.6, top-p 0.95, top-k 20, 600 new tokens.
- **Seeding:** the seed is set before every generation, so a (prompt, seed) pair reproduces the same report on the same software stack. A different GPU or library version can change the wording.

### Step 4. Verification

```
python test_suite.py              # expected: 20/20 pass
python expanded_test_suite.py     # expected: 194/194, precision = recall = F1 = 1.000
python reverify_saved.py          # re-scores saved reports with the frozen verifier
python category_breakdown.py; python hedge_ablation.py
```

### Step 5. Evaluation

```
python model_stats.py             # three-model table, mean +- SD over seeds, plus LaTeX
python seed_stats.py; python seed_categories.py
python llm_judge.py --set all; python judge_vs_verifier.py
python make_annotation_sheet.py   # blind human-annotation sheet (Mistral, seed 1)
python score_annotation.py --judge llm_judge_heldout.json [--csv2 annotation_sheet_2.csv]
python grounding_analysis.py --inputs pipeline_results_seeds.json pipeline_results_models.json --tag old_t055
```

- `score_annotation.py` needs the completed human annotation sheet.
- `llm_judge.py` reads `annotation_guide.md`, which is included.

### Step 6. Figures and appendix

```
python make_appendix.py; python make_fig_claims.py; python make_fig_frames.py
python make_fig_casestudy.py pilot_clip.mp4 A --out clip_a.png
python make_fig_casestudy.py clip3_fwc.mp4 B --frame-idx 665 --out clip_b.png
python make_fig_dataset.py; python make_fig_detections.py
```

### Step 7. Richness-label and backoff-threshold experiments

1. Copy the original results into `backup/`:
   ```
   mkdir backup logs
   copy pipeline_results_models.json backup\
   ```
   `run_experiments.py` and `detection_cache.py` read the stored theta 0.55 evidence from that copy.
2. Run:
   ```
   python detection_cache.py dump pilot_clip.mp4 clip3_fwc.mp4      # one detector pass per clip
   python detection_cache.py build --thetas 0.50 0.55 0.60           # checks the 0.55 rebuild equals the stored evidence
   python exp2_theta_table.py
   run_all_experiments.cmd                                           # 360 reports, then experiments_summary.py
   ```

On Linux or macOS, run the commands inside `run_all_experiments.cmd` one by one.

## 3. Expected outputs

| step | main outputs |
|---|---|
| 1 | `fathomnet_reef/images/`, `fathomnet_reef/labels/` (98,217 train and 32,238 val images) |
| 2 | `runs/detect/runs_ablation/yolo26s/weights/best.pt`, `ablation_results.json` |
| 3 | `pipeline_results_seeds.json`, `pipeline_results.json`, `pipeline_results_models.json`, `theta_sweep.json`, `sample_variance.json` |
| 4 | test pass counts on the console (20/20 and 194/194), category and hedge tables |
| 5 | `model_stats_all.txt` (with the LaTeX table), `llm_judge_all.json`, `judge_vs_verifier.txt`, `annotation_sheet.csv`, the scoring report, `model_metrics_<tag>.csv` |
| 6 | `appendix_reports.tex`, `fig_claims.png`, `clip_a.png`, `clip_b.png`, the dataset, detection and frames figures |
| 7 | `detections_*.json`, `evidence_t050.json`, `evidence_t060.json`, `results_taxonlabel_t0XX.json`, `experiments_summary.md`, `summary_*.csv` |

The exact output file names are in each script's header.

## Which script produces which table or figure

| paper output | script(s) |
|---|---|
| Figure 1 (video frames) | `make_fig_frames.py` |
| Figure 2 (claims per condition) | `make_fig_claims.py` (reads `pipeline_results.json` from `promote_seed42.py`) |
| Case-study figures, Clip A and Clip B | `make_fig_casestudy.py` |
| Dataset figure (class distribution) | `make_fig_dataset.py` |
| Detection examples figure | `make_fig_detections.py` |
| Detector comparison table | `ablation.py` |
| Condition table (Table 3, mean ± SD over seeds) | `run_seeds.py` → `seed_stats.py`, `build_condition_table.py` |
| Error categories per condition | `seed_categories.py` |
| Multi-model table (Qwen3-8B, Mistral-7B, Llama-3.1-8B) | `run_models.py` → `model_stats.py` |
| Verifier evaluation (controlled cases, precision/recall, per category) | `test_suite.py`, `expanded_test_suite.py`, `category_breakdown.py` |
| Hedge-vocabulary sensitivity | `hedge_ablation.py` |
| Backoff-threshold sensitivity | `theta_sweep.py` |
| Variance check for the single-seed case studies | `sample_variance.py` |
| LLM-judge baseline and agreement with the verifier | `llm_judge.py`, `judge_vs_verifier.py` |
| Human evaluation (verifier and judge vs human labels) | `make_annotation_sheet.py` → `score_annotation.py` |
| Richness-label and backoff-threshold experiments | `detection_cache.py`, `exp2_theta_table.py`, `run_experiments.py`, `grounding_analysis.py`, `experiments_summary.py` |
| Appendix (case-study reports sentence by sentence) | `make_appendix.py` |

## 4. The frozen verifier

`claim_parser.py` and `claim_schema.py` are verifier v2, frozen on 2026-12-03.

- Their SHA-256 hashes are in `verifier_freeze.txt`. `run_experiments.py`, `grounding_analysis.py` and `score_annotation.py` refuse to run if a hash differs.
- For that reason, the two files in this folder are **the originals, byte-identical, with no added comments.** These are the files the code imports.
- **Commented copies** are in `verifier_annotated/`. They have a header and inline comments, and the code is identical (same syntax tree). Read those copies to understand the verifier, but don't import them or copy them over the originals, because the hashes would no longer match.

Check the hashes:

```
python -c "import hashlib;[print(hashlib.sha256(open(f,'rb').read()).hexdigest(), f) for f in ('claim_parser.py','claim_schema.py')]"
```

## 5. Files

### Included

| file | why it is needed |
|---|---|
| `fathomnet_pull.py` | Pulls FathomNet annotations, audits classes and builds the candidate manifest |
| `curate_fixed.py` | Selects reef classes and makes the leakage-free train/val split |
| `fetch_images.py` | Downloads images and writes YOLO labels for the split |
| `reconcile_images.py` | Removes split entries whose image failed to download |
| `worms_backoff.py` | Looks up WoRMS families for taxonomic backoff |
| `ablation.py` | Trains and evaluates the detectors, including the paper's YOLO26s |
| `evidence_bridge.py` | Tracking to evidence record: detector + BoT-SORT + backoff + diversity statistics |
| `theta_sweep.py` | Backoff-threshold sweep |
| `detection_cache.py` | Caches detections once, then rebuilds evidence at any theta without the detector |
| `exp2_theta_table.py` | Entry counts per theta, and the choice of theta_low and theta_high |
| `generate_report.py` | Prompt construction for the 4 conditions, chat templates, decoding |
| `run_seeds.py` | Qwen3-8B, all conditions, 5 seeds |
| `promote_seed42.py` | Makes `pipeline_results.json` (seed 42), which the figures read |
| `run_models.py` | Mistral and Llama runs (resumable) |
| `sample_variance.py` | Extra samples per (condition, seed) for the variance analysis |
| `run_experiments.py` | Richness-label and threshold experiment runs (resumable) |
| `run_all_experiments.cmd` | Runs the experiments end to end, one GPU job at a time |
| `claim_parser.py`, `claim_schema.py` | Frozen verifier (originals) |
| `verifier_annotated/` | Commented copies of the verifier |
| `reverify_saved.py` | Re-scores saved reports with the verifier |
| `test_suite.py` | Verifier unit tests (20 cases) |
| `expanded_test_suite.py` | Labelled verifier test set (194 cases) |
| `category_breakdown.py` | Per-category verifier detection results |
| `hedge_ablation.py` | Effect of the hedge vocabulary |
| `build_condition_table.py` | Per-condition claim tables, imported by the stats scripts |
| `model_stats.py` | Three-model table (mean ± SD over seeds) |
| `seed_stats.py`, `seed_categories.py` | Seed-level statistics and error categories |
| `grounding_analysis.py` | Grounding measures, written as `model_metrics_<tag>.csv` |
| `experiments_summary.py` | Summary of the richness-label and threshold experiments |
| `make_annotation_sheet.py` | Builds the blind human-annotation sheet |
| `score_annotation.py` | Precision, recall and kappa of the verifier and judge against human labels |
| `llm_judge.py` | LLM-as-judge baseline |
| `judge_vs_verifier.py` | Judge vs verifier agreement |
| `make_appendix.py` | Appendix of example reports in LaTeX |
| `make_fig_casestudy.py`, `make_fig_claims.py`, `make_fig_dataset.py`, `make_fig_detections.py`, `make_fig_frames.py` | Paper figures |
| `fathomnet_reef/` | data.yaml, classes, backoff map, WoRMS taxonomy, the exact split and labels.zip (130,455 YOLO label files) |
| `configs/yolo26s_args.yaml` | Exact training settings of the paper detector |
| `verifier_freeze.txt` | Frozen verifier hashes |
| `annotation_guide.md` | Labelling rules, also used by `llm_judge.py` |

### Excluded

| file | reason |
|---|---|
| `app.py` | Web demo, not used for results |
| `apply_bridge_fix.py` | One-off patcher, already applied to `evidence_bridge.py` |
| `check_box_sizes.py`, `check_chat_templates.py`, `check_qwen_unchanged.py`, `check_train_val_balance.py` | Check scripts |
| `compare_classes.py`, `compare_evidence.py`, `diagnose_zero_classes.py`, `inspect_manifest.py`, `list_common_names.py`, `list_hard_failures.py`, `list_manifest_fields.py`, `scan_frames.py`, `preview_frames.py` | Debug and inspection |
| `demo_run.py`, `dump_evidence.py`, `save_evidence.py`, `snapshots.py` | Demo helpers |
| `lol.py`, `pr_check.py`, `test_qwen.py` | Scratch and smoke tests |
| `*_backup.py` (claim_parser, claim_schema, evidence_bridge, expanded_test_suite, generate_report) | Old versions |
| `verifier_delta.py` | Needs the old v1 verifier (excluded); it compares v1 with v2 only |
| `reverify_only.py` | Superseded by `reverify_saved.py` |
| `run_pipeline.py` | Superseded by `run_seeds.py` + `promote_seed42.py` |
| `train.py` | Trains YOLO26l-P2, which is not the paper's detector |
| `exp_progress.py`, `make_experiments_zip.py` | Progress and packaging utilities |
| videos, model weights, images, `manifest.json`, results JSONs, annotation sheets | Data and outputs, not code. They are too large, or held out, or both |
