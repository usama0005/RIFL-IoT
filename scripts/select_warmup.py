#!/usr/bin/env python
"""Selection on validation seeds. Rule (fixed before results): score = mean over B2,B4,B5 of clean failure rate (acc<70%).
Eligible if mean drift accuracy over the 3 methods >= baseline drift mean - 1.0 point. Pick lowest failure rate, tie -> clean accuracy.
Usage: python scripts/select_warmup.py <summary.csv> <log_key>"""
import csv, json, sys, os, collections
import numpy as np
path, key = sys.argv[1], sys.argv[2]
M = ["B2_naive", "B4_rifl_iot", "B5_blind_mask"]
acc = collections.defaultdict(dict)
for r in csv.DictReader(open(path)):
    acc[(r["condition"], r["method"])][int(r["seed"])] = float(r["accuracy"]) * 100
names = sorted({c.split("_", 1)[1] for c, _ in acc})
rows = []
for n in names:
    fr = [np.mean([v < 70 for v in acc[(f"clean_{n}", m)].values()]) for m in M]
    ca = [np.mean(list(acc[(f"clean_{n}", m)].values())) for m in M]
    da = [np.mean(list(acc[(f"drift_{n}", m)].values())) for m in M]
    rows.append(dict(candidate=n, fail_rate=float(np.mean(fr)), fail_by_method=[round(float(x), 3) for x in fr],
                     clean_acc=float(np.mean(ca)), drift_acc=float(np.mean(da))))
base = [r for r in rows if r["candidate"] == "base"][0]
for r in rows:
    r["eligible"] = bool(r["drift_acc"] >= base["drift_acc"] - 1.0)
print(f"{'candidate':<10}{'fail rate':>10}{'B2/B4/B5 fails':>22}{'clean':>8}{'drift':>8}  eligible")
for r in sorted(rows, key=lambda r: (r["fail_rate"], -r["clean_acc"])):
    print(f"{r['candidate']:<10}{r['fail_rate']:10.3f}{str(r['fail_by_method']):>22}{r['clean_acc']:8.2f}{r['drift_acc']:8.2f}  {r['eligible']}")
elig = sorted([r for r in rows if r["eligible"]], key=lambda r: (r["fail_rate"], -r["clean_acc"]))
choice = elig[0]["candidate"] if elig else None
print("\nSELECTED BY THE RULE:", choice)
os.makedirs("results/summary", exist_ok=True)
lp = "results/summary/selection_log.json"
log = json.load(open(lp)) if os.path.exists(lp) else {}
log[key] = dict(rule="mean clean failure rate over B2/B4/B5 (acc<70), eligible if mean drift acc >= base-1.0; tie by clean acc",
                validation_seeds="100-149", candidates=rows, selected=choice)
json.dump(log, open(lp, "w"), indent=1)
print("logged to", lp, "key", key)
