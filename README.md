# RIFL-IoT

**Reliability-aware continual adaptation of LLM-guided IoT decisions from implicit physical feedback.**

A frozen large language model (LLM) reads sensor data, names the operating condition and proposes an action. A small external policy (a pursuit learning automaton) chooses the action that is executed and learns online from the feedback the physical system returns. That feedback can be noisy, delayed, missing or corrupted by faulty sensors. RIFL-IoT scores each feedback event for trustworthiness from the sensor readings alone and uses the score to set how strongly the event updates the policy. The LLM is never retrained.

The method has three parts:

- **Reliability weight.** Each event passes three checks: range, liveness and cross-channel agreement. The result is a weight ρ ∈ {0, κ, 1} that scales the learning step. A learned, continuous ρ is also included.
- **LLM-anchored confidence gate.** The policy departs from the LLM's advice only when reliable evidence shows that another action is better.
- **Bounded escape.** Every alternative action can be tried a limited number of times, so the policy can recover when the LLM's advice is wrong. The cost of these trials is bounded.

This repository contains the code, configurations, cached LLM answers and per-seed results needed to reproduce every table and figure reported in the paper.

## Results at a glance

All numbers below are on the 50 test seeds (200–249), using the frozen configuration and the Qwen2.5-7B-Instruct LLM unless stated otherwise. The full tables are in `results/tables/`.

| Hydraulic condition monitoring, decision accuracy (%) | LLM only | Vote prior | B4+ (anchored) | B4+esc (with escape) |
|---|---|---|---|---|
| Clean feedback | 87.0 | 93.9 | **97.4** | 96.6 |
| 50% mixed corruption | 87.0 | 93.9 | **97.1** | 95.7 |
| One-channel adversary, 30% | 87.0 | 93.9 | **96.9** | 94.6 |
| Wholly wrong LLM prior | 87.0 | 2.1 | 12.2 | **54.3** |

| Other LLMs, clean feedback | LLM only | B4+ | B4+esc |
|---|---|---|---|
| Llama-3.1-8B | 53.5 | 58.6 | **76.3** |
| Qwen2.5-3B | 59.2 | 61.3 | **75.7** |

| Closed-loop building cooling (CityLearn), clean feedback | Reward | Comfort violations (%) | Cooling energy (kWh) |
|---|---|---|---|
| LLM only | 0.826 | 33.7 | 1285 |
| B4+esc | **0.880** | **30.9** | **677** (−47%) |

## Repository layout

```
rifl_iot/                 the method and the environments
  agents/                 B0 (LLM only), B2 (naive feedback), B4 (RIFL-IoT), B5 (blind attenuation), B6 (robust median),
                          bandit baselines, and the gated "+" learners with the bounded escape (plus.py)
  learning/               pursuit automaton, confidence gate, bandits, temporal credit
  reliability/            rule-based reliability (estimator.py) and learned reliability (learned.py)
  feedback/               feedback channels and every corruption, delay, missing-data and conflict model
  environment/            hydraulic benchmark (UCI), coupled variant, closed-loop building (CityLearn)
  llm/                    prompts, parsing, OpenAI-compatible client, answer cache
  experiments/            runners
configs/
  env_default.yaml        shared settings; building_base.yaml for the building environment
  test/                   test suites, seeds 200-249 (frozen configuration)
  val/                    selection experiments, seeds 100-149
  dev/                    development experiments, seeds 0-49
scripts/
  run_experiments.sh      rerun the experiments
  make_results.sh         rebuild every table and figure from the per-seed results
  launch.py, run.py       run one configuration (launch.py splits it over processes)
  analyze_*.py, make_*.py analysis, tables and figures
  select_*.py             selection rules applied to the validation runs
cache/                    cached LLM answers (all LLMs and both environments)
results/
  summary/                per-seed results of every experiment and the selection record (selection_log.json)
  tables/                 CSV tables
  latex/                  LaTeX table bodies
  figures/                figures (PDF)
tests/                    unit tests of the learner components
```

## Installation

Python 3.10 or newer.

```bash
pip install -r requirements.txt
bash scripts/download_uci_hydraulic.sh data/uci_hydraulic
```

The building environment uses CityLearn 2023, which downloads its datasets on first use.

## Reproduce the tables and figures (a few minutes, no GPU)

```bash
bash scripts/make_results.sh
```

This rebuilds `results/tables`, `results/latex` and `results/figures` from the per-seed results in `results/summary`. Three outputs need the per-step logs of a full experiment run: the detection AUROC, the drift traces and the lock-in trace. For these the shipped versions are kept until the experiments are rerun. Bootstrap confidence intervals are resampled on every run, so their last digits can change; means, standard deviations and test statistics do not.

## Rerun the experiments

```bash
bash scripts/run_experiments.sh test    # every test suite (seeds 200-249)
bash scripts/run_experiments.sh val     # validation runs behind the main analysis (seeds 100-149)
bash scripts/run_experiments.sh dev     # development experiments (seeds 0-49)
bash scripts/make_results.sh
```

The runs answer every LLM prompt from `cache/`, so no GPU or LLM server is needed, and they reproduce the shipped per-seed results exactly. Set `N` to the number of processes, for example `N=16 bash scripts/run_experiments.sh test`. The test suites take about an hour on 16 cores, and the development experiments take several hours.

To query a live model instead, serve it with an OpenAI-compatible server and point `llm.base_url` in the configuration at it:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct-AWQ --port 8000
```

Any prompt that is missing from the cache is then sent to the server and added to the cache.

A single configuration can also be run on its own:

```bash
python scripts/launch.py configs/test/hydraulic_escape.yaml 16 --shared-cache cache/hydraulic_llm.sqlite
python scripts/summarize.py test_hydraulic_escape
```

## Experimental protocol

- **Seeds.** The seeds are split three ways:
  - development seeds 0–49, used while building the method;
  - validation seeds 100–149, used for every selection;
  - test seeds 200–249, used once with the frozen configuration.
- **Frozen configuration.** `results/summary/selection_log.json` records each selection rule, its candidates and the chosen value. The `FINAL_CONFIGURATION_FROZEN` entry gives the configuration used on the test seeds.
- **LLM.** Qwen2.5-7B-Instruct-AWQ, temperature 0, at most 256 tokens. Llama-3.1-8B-Instruct, Qwen2.5-3B-Instruct and Qwen2.5-1.5B-Instruct are used for the LLM comparison.
- **Learner.**
  - Pursuit automaton with α = 0.04 and p_min = 0.01.
  - Vote prior over the first k = 9 visits, with ω = 0.99 for the plain learners and ω = 0.9 for the gated learners.
  - Temporal credit is off (h = ∞).
- **Reliability.** ρ = v_range · v_stuck · v_agree, with τ = 0.5 and κ = 0.2.
- **Gate.** z = 1.0, ε = 0.02, γ = 0.998.
- **Escape.** z_u = 0.5, ξ = 0.10, at most 5 escape steps per context and action.
- **Statistics.** Paired Wilcoxon tests over seeds, Holm correction within each table, and win/tie/loss counts.

## Compared methods

| ID | Method |
|---|---|
| B0_vanilla | LLM only, no learning |
| B0_vote | Vote prior only, no learning |
| B2_naive | Learns from feedback as if it were always reliable |
| B5_blind_mask | Content-blind random attenuation of feedback |
| B4_rifl_iot | Reliability-weighted learning (RIFL-IoT, plain learner) |
| B2_plus, B5_plus, B4_plus | The same learners with the LLM-anchored confidence gate; B4_plus is the anchored mode |
| B4_plus_esc | B4_plus with the bounded escape (recovery mode) |
| RIFL_learn | B4_plus with the learned reliability |
| B6_robust_median | Median-of-means feedback estimate |
| E5_* | Bandit baselines: UCB1, delay-adjusted UCB, sliding-window UCB, median UCB, ρ-weighted UCB, ρ-weighted Thompson sampling, Exp3.P, BARBAR and multi-layer active arm elimination |

## Data

- Hydraulic benchmark: UCI *Condition Monitoring of Hydraulic Systems* (Helwig et al.). The sensor data are real. Actions, costs, breakdown probabilities and the feedback channels are simulated on top of them.
- Building benchmark: CityLearn 2023, with LSTM indoor-temperature dynamics. The validation runs use the `phase_1` dataset. The test runs use 30-day windows of `phase_2_online_evaluation_1`, which covers the same buildings in different months.

## Tests

```bash
python -m unittest discover -s tests
```
