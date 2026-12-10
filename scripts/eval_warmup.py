#!/usr/bin/env python
"""Validation summary. Failure = accuracy < 70% (clean conditions only). Usage: python scripts/eval_warmup.py <summary.csv>"""
import csv, sys, collections
import numpy as np
rows = list(csv.DictReader(open(sys.argv[1])))
g = collections.defaultdict(dict)
for r in rows:
    g[(r["condition"], r["method"])][int(r["seed"])] = float(r["accuracy"]) * 100
print(f"{'condition':<14}{'method':<14}{'n':>3} {'mean':>7} {'sd':>6} {'median':>7} {'failed<70':>10}  failed seeds (clean only)")
for (c, m), d in sorted(g.items()):
    v = np.array([d[s] for s in sorted(d)])
    if c.startswith("clean"):
        bad = [s for s in sorted(d) if d[s] < 70]
        fl, ls = f"{len(bad)}/{len(v)}", str(bad)
    else:
        fl, ls = "-", ""
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    print(f"{c:<14}{m:<14}{len(v):>3} {v.mean():7.2f} {sd:6.2f} {np.median(v):7.2f} {fl:>10}  {ls}")
