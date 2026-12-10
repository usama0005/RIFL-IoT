#!/usr/bin/env bash
# Run the experiments behind the reported results. LLM answers come from cache/, so no GPU or LLM server is needed.
# usage: bash scripts/run_experiments.sh [test|val|dev|all]     (default: test)
#        N=16 bash scripts/run_experiments.sh test               (N = number of processes, default: all cores)
# Then rebuild the tables and figures with: bash scripts/make_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
N=${N:-$(nproc)}
WHAT=${1:-test}
HC=cache/hydraulic_llm.sqlite
launch() { $PY scripts/launch.py "$@"; }
want() { [[ $WHAT == "$1" || $WHAT == all ]]; }

if want test; then   # test seeds 200-249, frozen configuration, each suite run once
  for c in hydraulic hydraulic_escape severity severity_escape \
           llm_llama8b llm_llama8b_escape llm_qwen3b llm_qwen3b_escape llm_qwen1p5b llm_qwen1p5b_escape; do
    launch configs/test/$c.yaml "$N" --shared-cache $HC
  done
  for c in coupled coupled_escape; do launch configs/test/$c.yaml "$N" --split-seeds --shared-cache $HC; done
  for c in building building_ref building_qwen1p5b building_qwen1p5b_ref; do launch configs/test/$c.yaml "$N" --split-seeds; done
fi

if want val; then    # validation seeds 100-149: the runs read by scripts/make_results.sh
  launch configs/test/hydraulic.yaml "$N" --seeds 100 101 102 103 104 --eid val_hydraulic --shared-cache $HC
  launch configs/test/hydraulic_escape.yaml "$N" --split-seeds --seeds 100 101 102 103 104 --eid val_hydraulic_escape --shared-cache $HC
  launch configs/val/building.yaml "$N" --split-seeds
  launch configs/val/building_ref.yaml "$N" --split-seeds
  launch configs/val/escape.yaml "$N" --shared-cache $HC
  launch configs/val/sensitivity.yaml "$N"
  $PY scripts/tidy.py val_sensitivity
fi

if want dev; then    # development seeds 0-49
  $PY scripts/run.py --config configs/dev/main.yaml
  $PY scripts/run.py --config configs/dev/base.yaml
  $PY scripts/run.py --config configs/dev/robust_median.yaml
  for i in 0 1 2 3 4 5; do $PY scripts/run.py --config configs/dev/baselines_p$i.yaml; done
  for c in main_hinf severity mitigation sensitivity misattribution clock_skew coupled gated gated_skew ablation ablation_gated detection vote; do
    launch configs/dev/$c.yaml "$N"
  done
  $PY scripts/tidy_main.py full
  $PY scripts/tidy_baselines.py full
  for e in dev_main_hinf dev_severity dev_mitigation dev_sensitivity dev_misattribution dev_clock_skew dev_coupled \
           dev_gated dev_gated_skew dev_ablation dev_ablation_gated dev_detection dev_vote; do
    $PY scripts/tidy.py $e
  done
  $PY scripts/detection_metrics.py
  $PY scripts/failure_analysis.py
  $PY scripts/overhead.py
fi
echo "done; now run: bash scripts/make_results.sh"
