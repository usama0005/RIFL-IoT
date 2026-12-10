"""E10: per-step wall-clock of the adaptation layer (reliability + credit + update + policy sampling), separated from
the LLM call, plus policy-state memory. LLM answers come from the cache, so the LLM time measured here is the cache
lookup; the real vLLM latency (mean per call, from the original uncached run) is read from the stored summary.
usage: overhead.py  -> results/summary/e10_overhead.csv"""
import csv, os, pickle, shutil, sys, time
import numpy as np
sys.path.insert(0, ".")
from rifl_iot.agents.e5_agents import set_classifier, train_classifier
from rifl_iot.environment.calibration import compute_calibration_summary
from rifl_iot.environment.dataset import load_data
from rifl_iot.environment.dynamics import Dynamics
from rifl_iot.environment.env import MaintenanceEnv
from rifl_iot.environment.trajectory import generate_trajectory
from rifl_iot.experiments.runner import build_agent
from rifl_iot.llm.cache import build_llm
from rifl_iot.llm.prompts import build_system_prompt
from rifl_iot.utils.config import apply_overrides, load_config

shutil.copy("cache/hydraulic_llm.sqlite", "/tmp/e10_cache.sqlite"); os.chmod("/tmp/e10_cache.sqlite", 0o644)
cfg = load_config("configs/dev_mitigation.yaml"); cfg["llm"]["cache_path"] = "/tmp/e10_cache.sqlite"
cfg["e5"] = {"ucb_rho": {"c": 0.1}}
data = load_data(cfg["data"]); calib, pools = data.split(0.5, 12345, False)
sysp = build_system_prompt(compute_calibration_summary(data, calib)); llm = build_llm(cfg["llm"])
set_classifier(train_classifier(data, calib, "centroid"))
ov_full = {"mitigation.m1.on": True, "mitigation.m1.z": 4.0, "mitigation.m1.k": 5, "mitigation.m1.kappa_h": 0.5,
           "mitigation.m2.ref_rate": 0.05, "mitigation.m2.trust": True, "mitigation.m2.verify": True, "feedback.noise.eta": 0.3}
METHODS = [("B2_naive", {}), ("B4_rifl_iot", {}), ("B4_mitigated", ov_full), ("E5_ucb_rho", {}), ("B2_noLLM", {})]
rows = []
for method, ov in METHODS:
    c = apply_overrides(cfg, {"feedback.noise.eta": 0.3, **ov}); T_act, T_fb, T_llm, mem = [], [], [], []
    for seed in range(5):
        dyn = Dynamics(c["env"], c["run"]["schedule"]); traj, _ = generate_trajectory(dyn, pools, seed)
        env = MaintenanceEnv(data, dyn, traj, c["feedback"]); env.set_trusted_ref(seed, 0.05 if "M2" in str(ov) or method == "B4_mitigated" else 0.0)
        agent = build_agent(method, c, llm, sysp, seed)
        orig = llm.complete; box = [0.0]
        def timed(*a, **k):
            t0 = time.perf_counter(); r = orig(*a, **k); box[0] += time.perf_counter() - t0; return r
        llm.complete = timed
        for t in range(dyn.T):
            _, pub = env.deliver(t)
            t0 = time.perf_counter(); agent.receive_feedback(pub, t); T_fb.append(time.perf_counter() - t0)
            obs = env.observe(t); box[0] = 0.0
            t0 = time.perf_counter(); d = agent.act(obs, t); tot = time.perf_counter() - t0
            T_llm.append(box[0]); T_act.append(tot - box[0]); env.step(t, d.action)
        llm.complete = orig
        st = getattr(agent, "ca", None) or getattr(agent, "pols", None)
        mem.append(len(pickle.dumps(st)) + len(pickle.dumps(getattr(agent, "hist", {}))))
    layer = np.array(T_act) + np.array(T_fb)   # per-step adaptation layer = policy sampling + feedback processing
    rows.append(dict(method=method, n_steps=len(layer), adapt_us_median=1e6 * np.median(layer), adapt_us_p95=1e6 * np.percentile(layer, 95),
                     feedback_us_median=1e6 * np.median(T_fb), feedback_us_p95=1e6 * np.percentile(T_fb, 95),
                     llm_cached_lookup_us_median=1e6 * np.median(T_llm), llm_cached_lookup_us_p95=1e6 * np.percentile(T_llm, 95),
                     policy_state_bytes_median=float(np.median(mem))))
    print(method, {k: round(v, 1) for k, v in rows[-1].items() if k != "method"})
lat = [float(r["llm_latency_ms"]) for r in csv.DictReader(open("results/dev_main/summary.csv")) if r["method"] == "B0_vanilla" and r["seed"] == "0"][:1]
for r in rows: r["real_llm_latency_ms_mean_per_call"] = lat[0] if lat else float("nan")
with open("results/summary/e10_overhead.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
