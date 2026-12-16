@echo off
rem RELEASE HEADER
rem Purpose : Experiments 1-2 end to end: generate 120 reports each at theta 0.55,
rem           0.50 and 0.60 (taxon label), one GPU job at a time, then score.
rem Inputs  : backup\pipeline_results_models.json, evidence_t050.json, evidence_t060.json
rem Outputs : results_taxonlabel_t0XX.json, logs\*.log, experiments_summary.md, summary_*.csv
rem Run     : mkdir logs  then  run_all_experiments.cmd
rem Paper   : richness-label and backoff-threshold experiments
rem Runs Experiment 1 and 2 one after the other (one GPU job at a time), then scores.
rem Resumable: re-running skips reports already saved.
rem run from the folder this file is in (was an absolute path)
cd /d "%~dp0"
rem UTF-8 output so the logs keep non-ASCII characters
set PYTHONIOENCODING=utf-8
python -u run_experiments.py --richness-label taxon --theta 0.55 --out results_taxonlabel_t055.json >> logs\exp1_taxon_t055.log 2>&1 || exit /b 1
python -u run_experiments.py --richness-label taxon --theta 0.50 --evidence evidence_t050.json --out results_taxonlabel_t050.json >> logs\exp2_taxon_t050.log 2>&1 || exit /b 2
python -u run_experiments.py --richness-label taxon --theta 0.60 --evidence evidence_t060.json --out results_taxonlabel_t060.json >> logs\exp2_taxon_t060.log 2>&1 || exit /b 3
python -u experiments_summary.py --theta-low 0.50 --theta-high 0.60 > logs\summary.log 2>&1 || exit /b 4
echo ALL DONE
