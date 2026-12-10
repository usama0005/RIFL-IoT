"""Quick summary of a run: mean accuracy per condition x method, and paired difference to a reference.
usage: summarize.py experiment_id [reference_method]"""
import csv, glob, sys
import numpy as np
eid = sys.argv[1]; ref = sys.argv[2] if len(sys.argv) > 2 else "B4_plus"
sys.path.insert(0, "scripts")
from statlib import summary_files
D = {}
for f in summary_files(eid):
    for r in csv.DictReader(open(f)):
        D.setdefault((r["condition"], r["method"]), {})[int(r["seed"])] = 100 * float(r["accuracy"])
conds = sorted({c for c, _ in D}); meth = sorted({m for _, m in D})
print(f"{'condition':<16}" + "".join(f"{m:>16}" for m in meth))
for c in conds:
    line = f"{c:<16}"
    for m in meth:
        d = D.get((c, m))
        if not d: line += f"{'-':>16}"; continue
        v = f"{np.mean(list(d.values())):.1f}"
        base = D.get((c, ref))
        if base and m != ref:
            diff = np.array([d[s] - base[s] for s in d if s in base]); v += f" ({diff.mean():+.1f})"
        line += f"{v:>16}"
    print(line)
