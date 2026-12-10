"""Tidy per-seed table for dev_main: recompute accuracy and mean cost from steps.jsonl,
assert accuracy matches summary.csv, write results/summary/e2_per_seed.csv."""
import sys, json, re, csv, os, yaml
from collections import defaultdict

mode = sys.argv[1] if len(sys.argv) > 1 else "full"
cm = yaml.safe_load(open("configs/cost_matrix.yaml"))
summ = list(csv.DictReader(open("results/dev_main/summary.csv")))
if mode == "smoke":
    summ = [r for r in summ if r["seed"] == "0"]

FAMILY = {"clean": "noise", "noise": "noise", "corr": "corr", "symrep": "corr", "conflict": "missing",
          "miss": "missing", "delay": "delay", "drift": "drift"}
UNIT = {"noise": "pct", "corr": "pct", "symrep": "pct", "conflict": "pct", "miss": "pct", "delay": "steps"}

def cost(ctx, a, oracle):
    if a == oracle: return cm["correct"]
    if ctx == 2: return cm["wrong_continue_on_critical"] if a == 0 else cm["wrong_other_on_critical"]
    return cm["wrong_elsewhere"]

rows = []
for r in summ:
    arm, cond = r['condition'].split("_", 1)
    m = re.match(r"([a-z]+?)(\d*)$", cond) if not cond.startswith("drift") else None
    base = "drift" if cond.startswith("drift") else m.group(1)
    level = None if cond.startswith("drift") else (float(m.group(2)) if m.group(2) else None)
    fam = FAMILY[base]
    if cond in ("drift_noise30", "drift_delay10"): fam = "drift"
    path = f"runs/dev_main/{r["method"]}/{r["condition"]}/seed_{r["seed"]}/steps.jsonl"
    n = c = tot = 0
    for line in open(path):
        d = json.loads(line)
        n += 1; c += int(d["action"] == d["oracle_action"])
        tot += cost(d["true_context"], d["action"], d["oracle_action"])
    acc = c / n
    assert abs(acc - float(r['accuracy'])) < 1e-9, (path, acc, r['accuracy'])
    rows.append(dict(arm=arm, condition=cond, family=fam, level=level, level_unit=UNIT.get(base, ""),
                     method=r['method'], seed=int(r['seed']), accuracy=acc, mean_r_norm=r['mean_r_norm'],
                     exp_regret=r['exp_regret'], mean_cost=tot / n, acc_lt_70=int(acc < 0.70),
                     trajectory_hash=r['trajectory_hash']))
out = "results/summary/e2_per_seed.csv" if mode == "full" else "/tmp/e2_per_seed_smoke.csv"
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(mode, len(rows), "rows ->", out)
acc = defaultdict(list)
for r in rows:
    if r["arm"] == "vote": acc[(r["condition"], r["method"])].append(r["mean_cost"])
conds = list(dict.fromkeys(k[0] for k in acc)); meths = ["B0_vanilla","B2_naive","B5_blind_mask","B4_rifl_iot"]
print("mean cost/step, arm v2:", *[m[:6] for m in meths], sep="\t")
for c in conds:
    print(c, *[f"{sum(acc[(c,m)])/len(acc[(c,m)]):.3f}" for m in meths], sep="\t")
