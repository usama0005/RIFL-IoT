"""E3 detection metrics for B4's reliability score rho, per run, from ground-truth corruption flags.
Event level (events that were delivered and used by the learner). Score for 'corrupted' = 1 - rho; detection = (rho < 1).
Writes results/summary/e3_detection.csv (per run) and results/summary/e3_subtype_detection.csv (per run x corruption subtype).
ECE: events binned by rho value; |fraction clean in bin - mean rho in bin| weighted by bin size (rho read as P(event is clean))."""
import csv, glob, json, os
import numpy as np
from scipy.stats import rankdata

def auroc(score, label):
    label = np.asarray(label, bool)
    if label.all() or (~label).all(): return float("nan")
    r = rankdata(score); n1, n0 = label.sum(), (~label).sum()
    return float((r[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))

def run_metrics(base):
    fb = {json.loads(l)["origin_t"]: json.loads(l) for l in open(base + "/feedback.jsonl")}
    used = [json.loads(l) for l in open(base + "/feedback_processing.jsonl")]
    used = [p for p in used if p.get("used") and p["origin_true"] in fb]
    rho = np.array([p["rho"] for p in used]); cor = np.array([fb[p["origin_true"]]["corrupted_A"] for p in used], bool)
    ctype = [fb[p["origin_true"]]["corruption_type"] for p in used]
    det = rho < 1
    tp, fp, fn = (det & cor).sum(), (det & ~cor).sum(), (~det & cor).sum()
    ece = 0.0
    for v in np.unique(rho):
        m = rho == v; ece += m.mean() * abs((~cor[m]).mean() - v)
    out = dict(n_events=len(rho), corrupted_frac=float(cor.mean()),
               auroc=auroc(1 - rho, cor), detection_rate=float(det[cor].mean()) if cor.any() else float("nan"),
               fpr_clean=float(det[~cor].mean()) if (~cor).any() else float("nan"),
               f1=float(2 * tp / max(2 * tp + fp + fn, 1)) if cor.any() else float("nan"),
               ece=float(ece), frac_corrupted_pass_rho1=float((~det)[cor].mean()) if cor.any() else float("nan"))
    sub = {}
    for t in set(ctype):
        if t == "none": continue
        m = np.array([c == t for c in ctype]); sub[t] = (int(m.sum()), float(det[m].mean()))
    return out, sub

if __name__ == "__main__":
    sources = []   # (suite, method dir glob root, condition-name prefix map)
    for d in sorted(glob.glob("runs/dev_severity_p*")):
        for c in os.listdir(f"{d}/B4_rifl_iot"): sources.append(("e3", d, c, c))
    for c in ["noise10", "noise30", "noise50", "corr10", "corr30", "corr50", "symrep100", "conflict30"]:
        sources.append(("e2matched", "runs/dev_main", f"vote_{c}", c))
    rows, subrows = [], []
    for suite, d, cdir, cname in sources:
        for sd in sorted(glob.glob(f"{d}/B4_rifl_iot/{cdir}/seed_*")):
            seed = int(sd.split("_")[-1]); m, sub = run_metrics(sd)
            rows.append(dict(suite=suite, condition=cname, seed=seed, **m))
            for t, (n, dr) in sub.items(): subrows.append(dict(suite=suite, condition=cname, seed=seed, subtype=t, n=n, detection_rate=dr))
    for path, rs in (("results/summary/e3_detection.csv", rows), ("results/summary/e3_subtype_detection.csv", subrows)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
    print(len(rows), "run rows,", len(subrows), "subtype rows")
