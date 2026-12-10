"""E2 statistics. Reads results/summary/e2_per_seed.csv, writes results/summary/summary_stats.csv.
Plan (declared before any test): primary = paired Wilcoxon on per-seed accuracy, paired t alongside;
effect = paired mean diff (B4 - other) with 10k bootstrap 95% CI, Cohen d_z, win/tie/loss;
Holm within each family (one per paper table) and per metric, over all (condition x contrast) tests.
Views: base_all, base_excl10 (drops the 10 lock-in seeds), vote_all."""
import csv, math, sys
from collections import defaultdict
import numpy as np
from scipy import stats

ORIG_FAIL = {5, 7, 11, 19, 21, 24, 28, 33, 36, 40}
E2_METHODS = ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"]
E5_METHODS = ["B2_omega0", "B4_omega0", "B2_noLLM", "B4_noLLM", "E5_ucb1", "E5_ucb_delay", "E5_swucb",
              "E5_ts", "E5_exp3p", "E5_barbar", "E5_ucb_rho", "E5_ts_rho"]
METRICS = ["accuracy", "mean_r_norm", "exp_regret", "mean_cost"]
TARGET = "B4_rifl_iot"
rng = np.random.default_rng(12345)

data = defaultdict(dict)   # (arm,cond,method) -> {seed: row}
meta = {}
import os
for fn in ("results/summary/e2_per_seed.csv", "results/summary/e5_per_seed.csv"):
    if os.path.exists(fn):
        for r in csv.DictReader(open(fn)):
            data[(r["arm"], r["condition"], r["method"])][int(r["seed"])] = r
            meta.setdefault(r["condition"], r["family"])

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
    return adj

def vec(arm, cond, meth, metric, seeds):
    d = data[(arm, cond, meth)]
    return np.array([float(d[s][metric]) for s in seeds])

VIEWS = {"base_all": ("base", None), "base_excl10": ("base", ORIG_FAIL), "vote_all": ("vote", None)}
desc, contr = [], []
for view, (arm, excl) in VIEWS.items():
    conds = sorted({c for (a, c, m) in data if a == arm}, key=lambda c: list(meta).index(c))
    for cond in conds:
        seeds = sorted(set(range(50)) - (excl or set()))
        METHODS = E2_METHODS + [m for m in E5_METHODS if (arm, cond, m) in data]
        for meth in METHODS:
            row = dict(view=view, condition=cond, family=meta[cond], method=meth, n=len(seeds))
            for mt in METRICS:
                x = vec(arm, cond, meth, mt, seeds)
                row[mt + "_mean"] = x.mean(); row[mt + "_sd"] = x.std(ddof=1)
                if mt == "accuracy":
                    q1, med, q3 = np.percentile(x, [25, 50, 75])
                    row.update(accuracy_median=med, accuracy_iqr=q3 - q1,
                               n_fail_lt70=int((x < 0.7).sum()))
            desc.append(row)
        for meth in METHODS:
            if meth == TARGET: continue
            for mt in METRICS:
                a = vec(arm, cond, TARGET, mt, seeds); b = vec(arm, cond, meth, mt, seeds)
                d = a - b
                bs = rng.choice(d, size=(10000, len(d)), replace=True).mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                sd = d.std(ddof=1)
                dz = d.mean() / sd if sd > 0 else float("nan")
                pt = stats.ttest_rel(a, b).pvalue if sd > 0 else 1.0
                pw = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
                tol = 1e-12
                contr.append(dict(suite="e2" if meth in E2_METHODS else "e5", view=view, condition=cond, family=meta[cond], metric=mt,
                                  contrast=f"{TARGET} - {meth}", n=len(seeds), mean_diff=d.mean(),
                                  ci_lo=lo, ci_hi=hi, cohen_dz=dz, p_ttest=pt, p_wilcoxon=pw,
                                  wins=int((d > tol).sum()), ties=int((abs(d) <= tol).sum()),
                                  losses=int((d < -tol).sum())))
# Holm within (view, family, metric); for accuracy/cost "wins" mean higher/lower respectively
groups = defaultdict(list)
for i, c in enumerate(contr): groups[(c["view"], c["suite"], c["family"], c["metric"])].append(i)
for idx in groups.values():
    for key in ("p_wilcoxon", "p_ttest"):
        adj = holm([contr[i][key] for i in idx])
        for i, a in zip(idx, adj): contr[i][key + "_holm"] = a

def write(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
write("results/summary/summary_stats.csv", desc)
write("results/summary/contrasts.csv", contr)
print("(suites: e2 = B4 vs B0/B2/B5; e5 = B4 vs E5 baselines; Holm within suite x family x metric)")
print("wrote", len(desc), "descriptive rows and", len(contr), "contrast rows")
if len(sys.argv) > 1 and sys.argv[1] == "show":
    for c in contr:
        if c["metric"] == "accuracy" and c["view"] == "vote_all" and c["suite"] == "e5":
            print(f'{c["condition"]:14s} {c["contrast"][11:]:14s} d={100*c["mean_diff"]:+6.2f} [{100*c["ci_lo"]:+6.2f},{100*c["ci_hi"]:+6.2f}] pW_holm={c["p_wilcoxon_holm"]:.4f} w/t/l={c["wins"]}/{c["ties"]}/{c["losses"]}')
