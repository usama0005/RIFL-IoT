"""Tidy per-seed table for experiments run via launch.py: usage tidy.py <experiment_id> [extra metrics...]
Recomputes accuracy + cost from steps.jsonl (asserts it equals summary.csv), adds credit-mismatch and detection
columns when feedback logs exist. Writes results/summary/<experiment_id>_per_seed.csv."""
import csv, glob, json, sys, yaml
import numpy as np
eid = sys.argv[1]
cm = yaml.safe_load(open("configs/cost_matrix.yaml"))
def cost(ctx, a, o):
    if a == o: return cm["correct"]
    if ctx == 2: return cm["wrong_continue_on_critical"] if a == 0 else cm["wrong_other_on_critical"]
    return cm["wrong_elsewhere"]
rows = []
for f in sorted(glob.glob(f"results/{eid}_p*/summary.csv")):
    d = f.split("/")[1]
    for r in csv.DictReader(open(f)):
        base = f"runs/{d}/{r['method']}/{r['condition']}/seed_{r['seed']}"
        st = [json.loads(l) for l in open(base + "/steps.jsonl")]
        acc = float(np.mean([s["correct"] for s in st])); assert abs(acc - float(r["accuracy"])) < 1e-9, base
        out = dict(method=r["method"], condition=r["condition"], seed=int(r["seed"]), accuracy=acc,
                   mean_r_norm=float(r["mean_r_norm"]), exp_regret=float(r["exp_regret"]),
                   mean_cost=float(np.mean([cost(s["true_context"], s["action"], s["oracle_action"]) for s in st])),
                   acc_lt_70=int(acc < 0.7), trajectory_hash=r["trajectory_hash"],
                   acc_healthy=r.get("acc_healthy"), acc_degraded=r.get("acc_degraded"), acc_critical=r.get("acc_critical"))
        try:
            pr = [json.loads(l) for l in open(base + "/feedback_processing.jsonl")]
            used = [p for p in pr if p.get("used")]
            if used and "origin_resolved" in used[0]:
                out["frac_miscredited"] = float(np.mean([p["origin_resolved"] != p["origin_true"] for p in used]))
            if used and "rho" in used[0]:
                out["mean_rho"] = float(np.mean([p["rho"] for p in used]))
        except FileNotFoundError:
            pass
        try:
            sk = json.load(open(base + "/skew_log.json"))
            out["frac_miscredited"] = float(np.mean([t != b for t, b in sk]))
        except FileNotFoundError:
            pass
        rows.append(out)
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(f"results/summary/{eid}_per_seed.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
print(eid, len(rows), "rows ->", f"results/summary/{eid}_per_seed.csv")
