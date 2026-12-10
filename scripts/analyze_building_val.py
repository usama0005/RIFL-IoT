"""closed-loop building results (validation dataset, seeds 100-149): per method x condition means, and paired Wilcoxon
of each learner vs the raw LLM (B0_vanilla, clean run: the LLM ignores feedback, so its outcome is the same under every
feedback condition) and of escape vs no escape. Holm within each comparison family. Writes results/tables/i7_val.csv."""
import csv, glob, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, "scripts")
from statlib import r1, summary_files
D = {}
for f in summary_files("val_building") + summary_files("val_building_ref"):
    for r in csv.DictReader(open(f)):
        D.setdefault((r["method"], r["condition"]), {})[int(r["seed"])] = {k: float(r[k]) for k in ("accuracy", "mean_reward", "violation_rate", "energy_kwh", "n_escape")}
MET = [("mean_reward", 1, "reward"), ("violation_rate", 100, "viol%"), ("energy_kwh", 1, "kWh"), ("accuracy", 100, "agree%")]
def holm(ps):
    o = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for i, j in enumerate(o): run = max(run, min(1.0, (len(ps) - i) * ps[j])); adj[j] = run
    return adj
def paired(a, b, key):
    s = sorted(set(a) & set(b)); d = np.array([a[x][key] - b[x][key] for x in s])
    return d, (float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0)
rows = []
print(f"{'method':<12}{'condition':<16}" + "".join(f"{n:>10}" for _, _, n in MET) + f"{'escapes':>9}")
for (m, c) in sorted(D):
    v = D[(m, c)]
    print(f"{m:<12}{c:<16}" + "".join(f"{s*np.mean([x[k] for x in v.values()]):>10.3f}" if k == "mean_reward" else f"{s*np.mean([x[k] for x in v.values()]):>10.1f}" for k, s, _ in MET) + f"{np.mean([x['n_escape'] for x in v.values()]):>9.1f}")
ref = D[("B0_vanilla", "clean")]
fam = {"vs_raw_llm": [], "escape_vs_none": []}
for (m, c), v in sorted(D.items()):
    if m.startswith("B0"): continue
    for k, s, n in MET[:3]:
        d, p = paired(v, ref, k); fam["vs_raw_llm"].append({"method": m, "condition": c, "metric": n, "diff": s * d.mean(), "p": p,
                                                              "wtl": f"{(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}", "n": len(d)})
        if c.endswith("__esc"):
            d, p = paired(v, D[(m, c[:-5])], k); fam["escape_vs_none"].append({"method": m, "condition": c, "metric": n, "diff": s * d.mean(), "p": p,
                                                                                  "wtl": f"{(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}", "n": len(d)})
for name, rs in fam.items():
    for r, a in zip(rs, holm([r["p"] for r in rs])): r["p_holm"] = float(a); r["family"] = name; rows.append(r)
    print(f"\n{name} (paired, Holm over {len(rs)} tests; for viol% and kWh lower is better)")
    for r in rs: print(f"  {r['method']:<10}{r['condition']:<16}{r['metric']:<8}{r['diff']:>+9.3f}  W/T/L {r['wtl']:<9} p_holm {r['p_holm']:.1e}")
os.makedirs("results/tables", exist_ok=True)
with open("results/tables/i7_val.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["family", "method", "condition", "metric", "diff", "wtl", "n", "p", "p_holm"]); w.writeheader(); w.writerows(rows)
