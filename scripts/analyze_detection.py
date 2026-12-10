"""AUROC of (1 - rho) for detecting corrupted-A events, per condition and method. usage: analyze_detection.py eid method..."""
import glob, json, sys
import numpy as np
from scipy.stats import rankdata
eid, methods = sys.argv[1], sys.argv[2:]
rows = {}
for m in methods:
    for f in glob.glob(f"runs/{eid}_p*/{m}/*/seed_*/feedback_processing.jsonl"):
        c = f.split("/")[-3]
        truth = {e["origin_t"]: e["corrupted_A"] for e in map(json.loads, open(f.replace("feedback_processing", "feedback")))}
        for r in map(json.loads, open(f)):
            if r.get("used"):
                rows.setdefault((c, m), []).append((1 - r.get("rho_posterior", r["rho"]), truth[r["origin_true"]]))
def auc(v):
    s = np.array([x for x, _ in v]); y = np.array([bool(b) for _, b in v])
    if y.all() or not y.any(): return None
    r = rankdata(s); n1 = y.sum()
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
print(f"{'condition':<16}" + "".join(f"{m:>14}" for m in methods))
for c in sorted({c for c, _ in rows}):
    a = [auc(rows[(c, m)]) for m in methods]
    if any(x is not None for x in a):
        print(f"{c:<16}" + "".join(f"{x:>14.3f}" if x is not None else f"{'-':>14}" for x in a))
