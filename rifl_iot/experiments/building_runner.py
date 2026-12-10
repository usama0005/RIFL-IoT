"""runner: same agents as the hydraulic benchmark, closed-loop CityLearn building environment."""
import csv
import os
import time

import numpy as np
import yaml

from rifl_iot.environment.building import BuildingEnv, BuildingStubLLM
from rifl_iot.experiments.runner import build_agent
from rifl_iot.llm.cache import build_llm
from rifl_iot.utils.config import apply_overrides
from rifl_iot.utils.io import JsonlWriter, write_json

KEYS = ["accuracy", "mean_reward", "exp_regret", "violation_rate", "violation_rate_occupied", "energy_kwh",
        "perception_acc", "fb_corrupted_frac", "llm_calls_uncached", "n_escape", "overhead_ms_per_step"]


def run_single(cfg, method, cond, seed, llm):
    out_dir = os.path.join(cfg["output_root"], cfg["experiment_id"], method, cond, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)
    yaml.safe_dump(cfg, open(os.path.join(out_dir, "config_resolved.yaml"), "w"), sort_keys=False)
    env = BuildingEnv(cfg, seed)
    env.set_trusted_ref(seed, float((cfg.get("mitigation") or {}).get("m2", {}).get("ref_rate", 0.0)))
    agent = build_agent(method, cfg, llm, "", seed)
    steps, unc, t0, t_llm = [], 0, time.perf_counter(), 0.0
    w_proc = JsonlWriter(os.path.join(out_dir, "feedback_processing.jsonl"))
    for t in range(env.T):
        _, pub = env.deliver(t)
        for rec in agent.receive_feedback(pub, t):
            w_proc.write(rec)
        obs = env.observe(t)
        d = agent.act(obs, t)
        for r in d.llm_calls:
            unc += int(not r["cached"]); t_llm += 0.0 if r["cached"] else r["latency_ms"] / 1e3
        info = env.step(t, d.action)
        steps.append({"t": t, **info, "llm_context": d.llm_context, "llm_ranking": d.llm_ranking, "action": d.action,
                      "agent_state": agent.state_snapshot() if t % 24 == 0 else None})
    w_proc.close()
    env.finalize_steps(steps)
    steps = [s for s in steps if s["oracle_action"] is not None and s["r_norm"] is not None]
    w = JsonlWriter(os.path.join(out_dir, "steps.jsonl"))
    for s in steps: w.write(s)
    w.close()
    w = JsonlWriter(os.path.join(out_dir, "feedback.jsonl"))
    for ev in env.events: w.write({**ev.record(), "delivered": env.delivered(ev)})
    w.close()
    occ = [s for s in steps if s.get("violation_C") is not None]
    m = {"method": method, "condition": cond, "seed": seed, "window_start": env.start,
         "accuracy": float(np.mean([s["correct"] for s in steps])),
         "mean_reward": float(np.mean([s["r_norm"] for s in steps])),
         "exp_regret": float(np.sum([s["exp_regret"] for s in steps])),
         "violation_rate": float(np.mean([s["fail"] for s in steps])),
         "violation_rate_occupied": float(np.mean([s["fail"] for s in occ])) if occ else float("nan"),
         "energy_kwh": float(np.sum([s.get("energy_kwh", 0.0) for s in steps])),
         "perception_acc": float(np.mean([s["llm_context"] == s["true_context"] for s in steps])),
         "fb_corrupted_frac": float(np.mean([e.corrupted_A for e in env.events])),
         "llm_calls_uncached": unc, "n_escape": int(getattr(agent, "n_escape", 0)),
         "overhead_ms_per_step": 1e3 * max(time.perf_counter() - t0 - t_llm, 0.0) / env.T}
    write_json(os.path.join(out_dir, "metrics.json"), m)
    return m


def run_experiment(cfg):
    llm = BuildingStubLLM() if cfg["llm"]["backend"] == "building_stub" else build_llm(cfg["llm"])
    rows = []
    for cond, ov in cfg["conditions"].items():
        ccfg = apply_overrides(cfg, ov)
        for method in cfg["methods"]:
            for seed in cfg["seeds"]:
                m = run_single(ccfg, method, cond, seed, llm); rows.append(m)
                print(f"{method:<14} {cond:<12} seed={seed}  acc={m['accuracy']:.3f}  rew={m['mean_reward']:.3f}  "
                      f"viol={m['violation_rate']:.3f}  kWh={m['energy_kwh']:.0f}  perc={m['perception_acc']:.3f}  unc={m['llm_calls_uncached']}", flush=True)
    res = os.path.join(cfg["results_root"], cfg["experiment_id"]); os.makedirs(res, exist_ok=True)
    with open(os.path.join(res, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "condition", "seed", "window_start"] + KEYS, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    return rows
