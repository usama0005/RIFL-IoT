"""Shared helpers: one rounding rule, paired statistics, Holm."""
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
from scipy import stats
_RNG = np.random.default_rng(20241118)

def r1(x):
    """The single rounding rule: one decimal, round half up (on the decimal repr), returns float."""
    if x is None or (isinstance(x, float) and np.isnan(x)): return float("nan")
    return float(Decimal(repr(round(float(x), 9))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))

def pct(x): return r1(100 * x)

def boot_ci(x, n=10000):
    x = np.asarray(x, float)
    if len(x) < 2: return (float(x.mean()), float(x.mean()))
    b = _RNG.choice(x, size=(n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))

def paired(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); d = a - b; sd = d.std(ddof=1)
    lo, hi = boot_ci(d)
    pw = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    pt = stats.ttest_rel(a, b).pvalue if sd > 0 else 1.0
    return dict(n=len(d), mean_diff=float(d.mean()), ci_lo=float(lo), ci_hi=float(hi), p_wilcoxon=float(pw), p_ttest=float(pt),
                dz=float(d.mean() / sd) if sd > 0 else float("nan"), wins=int((d > 1e-12).sum()), ties=int((abs(d) <= 1e-12).sum()), losses=int((d < -1e-12).sum()))

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(o):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj

def add_holm(rows, family_key, pkey="p_wilcoxon"):
    fam = {}
    for i, r in enumerate(rows): fam.setdefault(family_key(r), []).append(i)
    for idx in fam.values():
        for i, a in zip(idx, holm([rows[i][pkey] for i in idx])): rows[i][pkey + "_holm"] = float(a)
    return rows


def summary_files(eid):
    """Per-seed summaries of one experiment: the local run directories if they exist, else the copy shipped in results/summary/runs."""
    import glob
    local = sorted(glob.glob(f"results/{eid}_p*/summary.csv")) + sorted(glob.glob(f"results/{eid}/summary.csv"))
    return local or sorted(glob.glob(f"results/summary/runs/{eid}.csv"))
