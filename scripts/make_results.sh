#!/usr/bin/env bash
# Rebuild every table and figure from the per-seed results.
# Reads results/<experiment>_p*/summary.csv when the experiments have been rerun, otherwise the copies in results/summary/runs.
# usage: bash scripts/make_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
mkdir -p results/tables results/latex results/figures

# development seeds 0-49
$PY scripts/analyze_dev.py
$PY scripts/make_dev_figures.py

# validation (seeds 100-149) and test (seeds 200-249) suites
$PY scripts/analyze_main.py val --hyd val_hydraulic --esc val_hydraulic_escape --bld val_building --bldref val_building_ref
$PY scripts/analyze_main.py test --hyd test_hydraulic --esc test_hydraulic_escape --bld test_building --bldref test_building_ref
$PY scripts/analyze_extra.py          # severity sweeps, coupled environment, other LLMs
$PY scripts/analyze_contrasts.py      # paired contrasts, robustness and LLM figures
$PY scripts/make_latex_tables.py      # LaTeX table bodies in results/latex

$PY scripts/check_consistency.py
echo "tables: results/tables  latex: results/latex  figures: results/figures"
