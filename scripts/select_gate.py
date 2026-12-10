"""Applies the rules declared in selection_log.json['PLUS_RULE_DECLARED'] (written before any result). Writes PLUS_FROZEN, OMEGA_FROZEN."""
import csv, glob, json
from collections import defaultdict
sl = json.load(open("results/summary/selection_log.json"))
def load(eid):
    acc = defaultdict(list)
    for f in glob.glob(f"results/{eid}_p*/summary.csv") + glob.glob(f"results/{eid}2_p*/summary.csv"):
        for r in csv.DictReader(open(f)):
            cand, c = r["condition"].split("__"); acc[(cand, c, r["method"])].append(float(r["accuracy"]))
    return acc
# plus
acc = load("val_gate"); conds = ["clean", "noise30", "noise50", "drift", "drift_noise30", "delay10", "corr30", "symrep100"]
cands = list(dict.fromkeys(k[0] for k in sorted(acc, key=lambda k: list(acc).index(k))))
res = []
for cd in cands:
    per = {}
    for c in conds:
        for m in ("B2_plus", "B5_plus", "B4_plus"):
            v = acc[(cd, c, m)]; assert len(v) == 50, (cd, c, m, len(v)); per[f"{m}|{c}"] = sum(v) / 50
    res.append(dict(candidate=cd, score=sum(per.values()) / len(per), b4_mean=sum(v for k, v in per.items() if k.startswith("B4")) / len(conds), per=per))
best = max(res, key=lambda r: r["score"])
sl["PLUS_SELECTION"] = dict(results=res, chosen=best["candidate"], score=best["score"])
nm = best["candidate"]; parts = dict(x.split("_", 0)[0:0] or [] for x in [])
om, z, e, g, cd = nm.split("_")
sl["PLUS_FROZEN"] = {"la.omega": float(om[2:]), "plus.z": float(z[1:]), "plus.eps": float(e[1:]), "plus.gamma": float(g[1:]), "plus.cd": cd != "cdoff", "plus.cd_lambda": 3.0}
for r in sorted(res, key=lambda r: -r["score"])[:6]: print(f"{r['candidate']:34s} score {100*r['score']:.2f}  B4+ mean {100*r['b4_mean']:.2f}")
print("worst", min(r["score"] for r in res) * 100)
print("CHOSEN", nm, sl["PLUS_FROZEN"])
b = {k: v for k, v in best["per"].items()}
for c in conds: print(f"  {c:14s}", "  ".join(f"{m[:7]} {100*b[m+'|'+c]:.1f}" for m in ("B2_plus", "B5_plus", "B4_plus")))
# omega for plain learners
acc = load("val_omega"); oc = ["clean", "noise30", "noise50", "drift", "drift_noise30", "delay10"]; ores = {}
for om in ("om0.5", "om0.6", "om0.75", "om0.9", "om0.95", "om0.99"):
    per = {f"{m}|{c}": sum(acc[(om, c, m)]) / 50 for c in oc for m in ("B2_naive", "B5_blind_mask", "B4_rifl_iot")}
    ores[om] = dict(score=sum(per.values()) / len(per), per=per)
    print(om, "score %.2f" % (100 * ores[om]["score"]), " B4:", " ".join(f"{c} {100*per['B4_rifl_iot|'+c]:.1f}" for c in oc))
bo = max(ores, key=lambda k: (ores[k]["score"], -float(k[2:])))
sl["OMEGA_SELECTION"] = dict(results=ores, chosen=float(bo[2:])); sl["OMEGA_FROZEN"] = float(bo[2:]); print("OMEGA chosen", bo)
json.dump(sl, open("results/summary/selection_log.json", "w"), indent=1)
