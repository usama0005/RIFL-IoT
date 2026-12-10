"""Applies ESCAPE_RULE to val_escape (validation seeds 100-149); writes ESCAPE_RESULT and
results/tables/val_escape.csv."""
import csv, glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
sys.path.insert(0, "scripts")
from statlib import r1, summary_files
D = {}
for f in summary_files("val_escape"):
    for r in csv.DictReader(open(f)):
        c, v = r["condition"].split("__")
        D.setdefault((r["method"], v, c), {})[int(r["seed"])] = 100 * float(r["accuracy"])
main = ["good_clean", "good_noise50", "p40_clean", "p40_noise50", "p100_clean", "p100_noise50"]
side = ["good_chanB50", "good_corr30", "good_targetedA30"]
variants = ["base", "mean_d15c10", "split_d10c05", "split_d10c10", "split_d15c05", "split_d15c10"]
rows, out = [], {}
for m in ("B4_plus", "B2_plus"):
    print(f"\n{m}\n{'variant':<14}" + "".join(f"{c.replace('good_',''):>13}" for c in main + side) + f"{'wrong-mean':>11}{'eligible':>9}")
    cand = []
    for v in variants:
        acc = {c: D[(m, v, c)] for c in main + side}
        diff = {c: np.mean([acc[c][s] - D[(m, 'base', c)][s] for s in acc[c]]) for c in main + side}
        loss = max(-diff["good_clean"], -diff["good_noise50"]); wm = float(np.mean([np.mean(list(acc[c].values())) for c in main[2:]]))
        el = v != "base" and loss <= 1.0
        print(f"{v:<14}" + "".join(f"{np.mean(list(acc[c].values())):>13.1f}" for c in main + side) + f"{wm:>11.1f}{str(el):>9}")
        for c in main + side:
            d = np.array([acc[c][s] - D[(m, 'base', c)][s] for s in sorted(acc[c])])
            rows.append({"method": m, "variant": v, "condition": c, "acc": r1(np.mean(list(acc[c].values()))), "diff_vs_base": r1(d.mean()),
                         "p": float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0, "wtl": f"{(d>0).sum()}/{(d==0).sum()}/{(d<0).sum()}"})
        if el: cand.append((wm, v, loss))
    if m == "B4_plus":
        if cand:
            best = max(w for w, _, _ in cand); tied = [(v, l) for w, v, l in cand if w >= best - 0.1]
            pick = sorted(tied, key=lambda x: (-int(x[0].split("_d")[1][:2]), int(x[0][-2:])))[0][0]
            out = {"chosen": pick, "candidates": {v: {"wrong_prior_mean": round(w, 2), "max_good_loss": round(l, 2)} for w, v, l in cand}}
        else:
            out = {"chosen": None, "note": "no variant eligible; escape reported as trade-off only"}
print("\nB4_plus result:", out)
with open("results/tables/val_escape.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
L = "results/summary/selection_log.json"; d = json.load(open(L)); d["ESCAPE_RESULT"] = out
json.dump(d, open(L + ".tmp", "w"), indent=1); os.replace(L + ".tmp", L)
