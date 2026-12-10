"""Experiment runner: methods x conditions x seeds, full trajectory logging."""
import csv
import os
import time

import numpy as np
import yaml

from rifl_iot.agents.blind_mask import BlindMaskAgent
from rifl_iot.agents.history import HistoryLLMAgent
from rifl_iot.agents.naive_feedback import NaiveFeedbackAgent
from rifl_iot.agents.rifl_iot_agent import ReliableFeedbackAgent
from rifl_iot.agents.vanilla import VanillaLLMAgent
from rifl_iot.environment.calibration import compute_calibration_summary
from rifl_iot.environment.dataset import load_data
from rifl_iot.environment.dynamics import Dynamics
from rifl_iot.environment.env import MaintenanceEnv
from rifl_iot.environment.trajectory import STREAM_IDS, generate_trajectory
from rifl_iot.evaluation.metrics import aggregate, summarize_run
from rifl_iot.llm.cache import build_llm
from rifl_iot.utils.config import apply_overrides, config_hash
from rifl_iot.utils.io import JsonlWriter, write_json

SCALAR_KEYS = ["accuracy", "mean_r_norm", "exp_regret", "fail_rate", "acc_healthy", "acc_degraded",
               "acc_critical", "perception_acc", "unknown_context_rate", "final_performance",
               "before_drift", "after_drift", "adaptation_gain", "adaptation_steps", "forgetting",
               "fb_delivered_frac", "fb_corrupted_frac", "fb_mean_delay",
               "llm_calls", "llm_calls_uncached", "tokens_in", "tokens_out", "llm_latency_ms",
               "parse_fail_rate", "overhead_ms_per_step"]


def build_agent(method, cfg, llm, system_prompt, seed):
    if method == "B0_vanilla":
        return VanillaLLMAgent(llm, cfg["llm"]["gen"], system_prompt)
    if method == "B2_naive":
        return NaiveFeedbackAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"],
                                  cfg.get("misattribution"))
    if method == "B1_history":
        return HistoryLLMAgent(llm, cfg["llm"]["gen"], system_prompt, H=cfg.get("b1", {}).get("H", 20))
    if method == "B4_rifl_iot":
        return ReliableFeedbackAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"],
                                     cfg.get("reliability"), cfg.get("temporal_credit"),
                                     cfg.get("misattribution"))
    if method == "B0_vote":
        from rifl_iot.agents.plus import VoteOnlyAgent
        return VoteOnlyAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"], cfg.get("misattribution"))
    if method in ("B2_vote", "B5_vote", "B4_vote"):
        from rifl_iot.agents.plus import PlusAgent
        mode = {"B2_vote": "naive", "B5_vote": "blind", "B4_vote": "reliable"}[method]
        pc = {**(cfg.get("plus") or {}), "anchor": "vote"}
        la_p = {**cfg["la"], **({"omega": pc["omega"]} if "omega" in pc else {})}
        return PlusAgent(method, llm, cfg["llm"]["gen"], system_prompt, seed, la_p, mode, cfg.get("reliability"),
                         pc, cfg.get("blind_mask"), cfg.get("misattribution"))
    if method in ("B2_inc", "B5_inc", "B4_inc"):
        from rifl_iot.agents.plus import PlusAgent
        mode = {"B2_inc": "naive", "B5_inc": "blind", "B4_inc": "reliable"}[method]
        pc = {**(cfg.get("plus") or {}), "anchor": "incumbent"}
        la_p = {**cfg["la"], **({"omega": pc["omega"]} if "omega" in pc else {})}
        return PlusAgent(method, llm, cfg["llm"]["gen"], system_prompt, seed, la_p, mode, cfg.get("reliability"),
                         pc, cfg.get("blind_mask"), cfg.get("misattribution"))
    if method in ("B2_plus", "B5_plus", "B4_plus"):
        from rifl_iot.agents.plus import PlusAgent
        mode = {"B2_plus": "naive", "B5_plus": "blind", "B4_plus": "reliable"}[method]
        la_p = {**cfg["la"], **({"omega": cfg["plus"]["omega"]} if "omega" in (cfg.get("plus") or {}) else {})}
        return PlusAgent(method, llm, cfg["llm"]["gen"], system_prompt, seed, la_p, mode, cfg.get("reliability"),
                         cfg.get("plus"), cfg.get("blind_mask"), cfg.get("misattribution"))
    if method in ("RIFL_learn", "RIFL_impute"):
        from rifl_iot.agents.plus import PlusAgent
        pc = {**(cfg.get("plus") or {}), "impute": method == "RIFL_impute", "debias": False}   # the reference enters the model itself
        la_p = {**cfg["la"], **({"omega": pc["omega"]} if "omega" in pc else {})}
        return PlusAgent(method, llm, cfg["llm"]["gen"], system_prompt, seed, la_p, "learned", cfg.get("reliability"),
                         pc, cfg.get("blind_mask"), cfg.get("misattribution"))
    if method == "B4_mitigated":
        from rifl_iot.agents.mitigated import MitigatedReliableAgent
        return MitigatedReliableAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"],
                                      cfg.get("reliability"), cfg.get("temporal_credit"),
                                      cfg.get("misattribution"), cfg.get("mitigation"))
    if method == "B5_blind_mask":
        return BlindMaskAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"],
                              cfg.get("blind_mask"), cfg.get("temporal_credit"),
                              cfg.get("misattribution"))
    if method in ("B2_omega0", "B4_omega0"):
        la0 = {**cfg["la"], "omega": 0.0}
        if method == "B2_omega0":
            return NaiveFeedbackAgent(llm, cfg["llm"]["gen"], system_prompt, seed, la0, cfg.get("misattribution"))
        return ReliableFeedbackAgent(llm, cfg["llm"]["gen"], system_prompt, seed, la0,
                                     cfg.get("reliability"), cfg.get("temporal_credit"), cfg.get("misattribution"))
    if method in ("B2_noLLM", "B4_noLLM"):
        from rifl_iot.agents.e5_agents import ClfNaiveAgent, ClfReliableAgent
        la0 = {**cfg["la"], "omega": 0.0}
        if method == "B2_noLLM":
            return ClfNaiveAgent(llm, cfg["llm"]["gen"], system_prompt, seed, la0, cfg.get("misattribution"))
        return ClfReliableAgent(llm, cfg["llm"]["gen"], system_prompt, seed, la0,
                                cfg.get("reliability"), cfg.get("temporal_credit"), cfg.get("misattribution"))
    if method.startswith("E5_"):
        from rifl_iot.agents.e5_agents import BanditAgent
        kind = method[3:]
        src = "clf" if kind.endswith("_clf") else "llm"
        kind = kind.replace("_clf", "")
        hp = (cfg.get("e5") or {}).get(kind, {})
        return BanditAgent("E5_" + kind, llm, cfg["llm"]["gen"], system_prompt, seed, hp,
                           cfg.get("reliability"), src, cfg.get("misattribution"))
    if method == "B6_robust_median":
        from rifl_iot.agents.robust_median import RobustMedianAgent
        return RobustMedianAgent(llm, cfg["llm"]["gen"], system_prompt, seed, cfg["la"],
                                 cfg.get("robust"), cfg.get("misattribution"))
    raise NotImplementedError(f"{method} is scheduled for a later phase")


def run_single(cfg, method, cond, seed, data, pools, llm, system_prompt):
    out_dir = os.path.join(cfg["output_root"], cfg["experiment_id"], method, cond, f"seed_{seed}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config_resolved.yaml"), "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    dyn = Dynamics(cfg["env"], cfg["run"]["schedule"])
    traj, thash = generate_trajectory(dyn, pools, seed)
    np.savez_compressed(os.path.join(out_dir, "env_trajectory.npz"), **traj)
    write_json(os.path.join(out_dir, "seeds.json"), {
        "seed": seed, "stream_ids": STREAM_IDS, "split_seed": cfg["data"]["split_seed"],
        "trajectory_hash": thash, "schedule": dyn.schedule_name, "config_hash": config_hash(cfg)})

    if (cfg.get("coupled") or {}).get("enabled"):
        from rifl_iot.environment.coupled import CoupledEnv
        env = CoupledEnv(data, dyn, traj, cfg["feedback"], pools, cfg["coupled"], seed)
    else:
        env = MaintenanceEnv(data, dyn, traj, cfg["feedback"])
    sk = (cfg.get("misattribution") or {}).get("skew")
    if sk:
        env.set_skew(seed, sk["mode"], sk.get("value", 0), cfg["feedback"].get("delay", 0))
    env.set_trusted_ref(seed, float((cfg.get("mitigation") or {}).get("m2", {}).get("ref_rate", 0.0)))
    agent = build_agent(method, cfg, llm, system_prompt, seed)
    w_steps = JsonlWriter(os.path.join(out_dir, "steps.jsonl"))
    w_proc = JsonlWriter(os.path.join(out_dir, "feedback_processing.jsonl"))
    w_llm = JsonlWriter(os.path.join(out_dir, "llm_calls.jsonl"))

    steps, llm_recs, t_llm_total, t_wall0 = [], [], 0.0, time.perf_counter()
    for t in range(dyn.T):
        _, public = env.deliver(t)
        for rec in agent.receive_feedback(public, t):
            w_proc.write(rec)
        obs = env.observe(t)
        t0 = time.perf_counter()
        d = agent.act(obs, t)
        t_act = time.perf_counter() - t0
        info = env.step(t, d.action)
        for r in d.llm_calls:
            w_llm.write(r)
            llm_recs.append(r)
            t_llm_total += 0.0 if r["cached"] else r["latency_ms"] / 1e3
        rec = {"t": t, **info, "llm_context": d.llm_context, "llm_ranking": d.llm_ranking,
               "action": d.action, "selection_probs": d.selection_probs,
               "agent_state": agent.state_snapshot(),
               "correct": int(d.action == info["oracle_action"]), "act_time_s": t_act}
        w_steps.write(rec)
        steps.append(rec)
    wall = time.perf_counter() - t_wall0

    delivered = []
    w_fb = JsonlWriter(os.path.join(out_dir, "feedback.jsonl"))
    for ev in env.events:
        dl = env.delivered(ev)
        delivered.append(dl)
        w_fb.write({**ev.record(), "delivered": dl})
    w_fb.close()
    if getattr(env, "skew_log", None):
        write_json(os.path.join(out_dir, "skew_log.json"), env.skew_log)
    for w in (w_steps, w_proc, w_llm):
        w.close()

    m = summarize_run(steps, dyn, env.events, delivered, cfg["metrics"])
    m.update({
        "method": method, "condition": cond, "seed": seed, "trajectory_hash": thash,
        "llm_calls": len(llm_recs),
        "llm_calls_uncached": sum(not r["cached"] for r in llm_recs),
        "tokens_in": sum(r["tokens_in"] for r in llm_recs),
        "tokens_out": sum(r["tokens_out"] for r in llm_recs),
        "llm_latency_ms": float(np.mean([r["latency_ms"] for r in llm_recs])) if llm_recs else 0.0,
        "parse_fail_rate": float(np.mean([not r["parse_ok"] for r in llm_recs])) if llm_recs else 0.0,
        "overhead_ms_per_step": 1e3 * max(wall - t_llm_total, 0.0) / dyn.T,
    })
    write_json(os.path.join(out_dir, "metrics.json"), m)
    return m


def run_experiment(cfg):
    if cfg["data"]["source"] == "synthetic_smoke" and not cfg.get("smoke_only"):
        raise RuntimeError("synthetic_smoke data is only allowed with smoke_only: true")
    data = load_data(cfg["data"])
    calib_idx, pools = data.split(cfg["data"]["calib_frac"], cfg["data"]["split_seed"],
                                  cfg["data"].get("stable_only", False))
    from rifl_iot.llm.prompts import build_system_prompt
    system_prompt = build_system_prompt(compute_calibration_summary(data, calib_idx))
    llm = build_llm(cfg["llm"])
    from rifl_iot.agents.e5_agents import set_classifier, train_classifier
    set_classifier(train_classifier(data, calib_idx, (cfg.get("e5") or {}).get("clf_kind", "centroid")))

    rows, hashes = [], {}
    for cond, overrides in cfg["conditions"].items():
        ccfg = apply_overrides(cfg, overrides)
        for method in cfg["methods"]:
            for seed in cfg["seeds"]:
                m = run_single(ccfg, method, cond, seed, data, pools, llm, system_prompt)
                key = (seed, ccfg["run"]["schedule"])
                if hashes.setdefault(key, m["trajectory_hash"]) != m["trajectory_hash"]:
                    raise AssertionError(f"trajectory mismatch for {key}: replay is broken")
                rows.append(m)
                print(f"{method:<14} {cond:<12} seed={seed}  acc={m['accuracy']:.3f}  "
                      f"r={m['mean_r_norm']:.3f}  perc={m.get('perception_acc', float('nan')):.3f}  "
                      f"fb_deliv={m['fb_delivered_frac']:.2f}  fb_corr={m['fb_corrupted_frac']:.2f}  "
                      f"hash={m['trajectory_hash']}")

    res_dir = os.path.join(cfg["results_root"], cfg["experiment_id"])
    os.makedirs(res_dir, exist_ok=True)
    existing_path = os.path.join(res_dir, "summary.csv")
    merged = {}
    if os.path.exists(existing_path):
        for r in csv.DictReader(open(existing_path)):
            r = {k: (None if v == "" else v) for k, v in r.items()}
            merged[(r["method"], r["condition"], r["seed"])] = r
    for r in rows:
        merged[(r["method"], r["condition"], str(r["seed"]))] = r
    rows = list(merged.values())

    with open(existing_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "condition", "seed", "trajectory_hash"] + SCALAR_KEYS,
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    agg_rows = []
    all_methods = sorted(set(r["method"] for r in rows))
    all_conditions = sorted(set(r["condition"] for r in rows))
    for cond in all_conditions:
        for method in all_methods:
            sub = [r for r in rows if r["method"] == method and r["condition"] == cond]
            if not sub:
                continue
            for k in SCALAR_KEYS:
                a = aggregate([r.get(k) for r in sub])
                agg_rows.append({"method": method, "condition": cond, "metric": k, **a})
    with open(os.path.join(res_dir, "summary_agg.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "condition", "metric", "mean", "sd", "ci95", "n"])
        w.writeheader()
        w.writerows(agg_rows)
    print(f"\nreplay check passed: {len(hashes)} unique (seed, schedule) trajectories, "
          f"identical across all methods/conditions")
    print(f"results -> {res_dir}/summary.csv, summary_agg.csv")
    return rows
