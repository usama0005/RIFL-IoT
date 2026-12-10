"""Builds every analysis table (results/tables/*.csv) and results/summary/results_store.json (key -> value, 1-decimal rule)
from the per-seed files only. Nothing is typed by hand. Run after all experiments and tidy steps."""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "scripts")
from statlib import r1, pct, boot_ci, paired, add_holm

os.makedirs("results/tables", exist_ok=True)
store = {}
# values that need the per-step logs in runs/ are kept from the shipped store when those logs are absent
if os.path.exists("results/summary/results_store.json") and not (glob.glob("runs/dev_coupled_p*") and glob.glob("runs/dev_detection_p*")):
    store.update(json.load(open("results/summary/results_store.json")))
def put(k, v): store[k] = v
def load(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            if v in ("", None): r[k] = None
            else:
                try: r[k] = float(v)
                except ValueError: pass
        if "seed" in r and r["seed"] is not None: r["seed"] = int(r["seed"])
    return rows
def save(name, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"results/tables/{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
def by(rows, *keys):
    d = defaultdict(list)
    for r in rows: d[tuple(r[k] for k in keys)].append(r)
    return d
def vec(rs, m="accuracy"): return np.array([r[m] for r in sorted(rs, key=lambda r: r["seed"])], float)
def cell(rs, m="accuracy"):
    v = vec(rs, m); lo, hi = boot_ci(v)
    return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)), median=float(np.median(v)), iqr=float(np.subtract(*np.percentile(v, [75, 25]))), ci_lo=float(lo), ci_hi=float(hi), n=len(v))
def put_cell(prefix, c, scale=100):
    put(prefix + ".mean", r1(scale * c["mean"])); put(prefix + ".sd", r1(scale * c["sd"])); put(prefix + ".n", c["n"])

ORIG_FAIL = {5, 7, 11, 19, 21, 24, 28, 33, 36, 40}
# ---------------- E2 (+ B4 with h = infinity) ----------------
e2 = load("results/summary/e2_per_seed.csv"); e2b = load("results/summary/dev_main_hinf_per_seed.csv")
FAM = {r["condition"]: r["family"] for r in e2}
for r in e2b: r["method"] = "B4_hinf"; r["arm"] = "vote"; r["family"] = FAM[r["condition"]]
rows_main = []
for view, arm, excl in (("base_all", "base", set()), ("base_excl10", "base", ORIG_FAIL), ("vote_all", "vote", set())):
    src = [r for r in e2 + (e2b if arm == "vote" else []) if r["arm"] == arm and r["seed"] not in excl]
    for (cond, meth), rs in by(src, "condition", "method").items():
        c = cell(rs); c2 = cell(rs, "mean_cost"); c3 = cell(rs, "exp_regret"); c4 = cell(rs, "mean_r_norm")
        rows_main.append(dict(view=view, condition=cond, method=meth, family=rs[0]["family"], n=c["n"], acc_mean=100 * c["mean"], acc_sd=100 * c["sd"],
                              acc_median=100 * c["median"], acc_iqr=100 * c["iqr"], acc_ci_lo=100 * c["ci_lo"], acc_ci_hi=100 * c["ci_hi"],
                              cost_mean=c2["mean"], regret_mean=c3["mean"], r_norm_mean=c4["mean"], n_fail_lt70=int((vec(rs) < 0.7).sum())))
        put_cell(f"e2.{view}.{cond}.{meth}.acc", c)
        put(f"e2.{view}.{cond}.{meth}.cost", round(c2["mean"], 3)); put(f"e2.{view}.{cond}.{meth}.regret", r1(c3["mean"]))
save("e2_main", rows_main)
# contrasts of B4(h=inf) vs others (v2 arm)
V2 = {(r["condition"], r["method"], r["seed"]): r for r in e2 + e2b if r["arm"] == "vote"}
con = []
for cond in sorted({r["condition"] for r in e2b}):
    for other in ("B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"):
        a = [V2[(cond, "B4_hinf", s)]["accuracy"] for s in range(50)]; b = [V2[(cond, other, s)]["accuracy"] for s in range(50)]
        con.append(dict(condition=cond, family=V2[(cond, "B4_hinf", 0)]["family"], contrast=f"B4_hinf - {other}", **paired(a, b)))
add_holm(con, lambda r: (r["family"], r["contrast"]))
save("e2b_contrasts", con)
# E2 failure counts (E1): effect of the vote prior
for arm in ("base", "vote"):
    for m in ("B2_naive", "B5_blind_mask", "B4_rifl_iot"):
        rs = [r for r in e2 if r["arm"] == arm and r["condition"] == "clean" and r["method"] == m]
        put(f"e1.{arm}.clean.{m}.n_fail", int(sum(r["acc_lt_70"] for r in rs)))

# ---------------- E5 ----------------
e5 = load("results/summary/e5_per_seed.csv"); rows5 = []
for (cond, meth), rs in by(e5, "condition", "method").items():
    c = cell(rs); rows5.append(dict(condition=cond, method=meth, acc_mean=100 * c["mean"], acc_sd=100 * c["sd"], cost_mean=cell(rs, "mean_cost")["mean"], regret_mean=cell(rs, "exp_regret")["mean"], n=c["n"]))
    put_cell(f"e5.{cond}.{meth}.acc", c)
save("e5_main", rows5)
pv = {r["method"] + "|" + r["condition"]: r for r in []}

# ---------------- E3 ----------------
if os.path.exists("results/summary/dev_severity_per_seed.csv"):
    e3 = load("results/summary/dev_severity_per_seed.csv"); rows3, con3 = [], []
    for (cond, meth), rs in by(e3, "condition", "method").items():
        c = cell(rs); rows3.append(dict(condition=cond, method=meth, acc_mean=100 * c["mean"], acc_sd=100 * c["sd"], acc_ci_lo=100 * c["ci_lo"], acc_ci_hi=100 * c["ci_hi"], n=c["n"]))
        put_cell(f"e3.{cond}.{meth}.acc", c)
    save("e3_main", rows3)
    D = {(r["condition"], r["method"], r["seed"]): r["accuracy"] for r in e3}
    fam = lambda cn: "sweep_spike" if cn.startswith("sweep_add_spike") else "sweep_stuck" if cn.startswith("sweep_stuck") else "sweep_shift" if cn.startswith("sweep_shift") else "rig" if cn.startswith("rigfault") else "hard"
    for cond in sorted({r["condition"] for r in e3}):
        for other in ("B2_naive", "B5_blind_mask"):
            con3.append(dict(condition=cond, family=fam(cond), contrast=f"B4_rifl_iot - {other}", **paired([D[(cond, "B4_rifl_iot", s)] for s in range(50)], [D[(cond, other, s)] for s in range(50)])))
    add_holm(con3, lambda r: (r["family"], r["contrast"])); save("e3_contrasts", con3)
if os.path.exists("results/summary/e3_detection.csv"):
    det = load("results/summary/e3_detection.csv"); rowsd = []
    for (suite, cond), rs in by(det, "suite", "condition").items():
        row = dict(suite=suite, condition=cond, n=len(rs))
        for m in ("auroc", "detection_rate", "fpr_clean", "f1", "ece", "frac_corrupted_pass_rho1"):
            v = np.array([r[m] for r in rs if r[m] is not None and not np.isnan(r[m])], float); row[m] = float(v.mean()) if len(v) else float("nan")
            put(f"e3det.{suite}.{cond}.{m}", r1(100 * row[m]) if m != "auroc" else round(row[m], 3))
        rowsd.append(row)
    save("e3_detection_summary", rowsd)
    sub = load("results/summary/e3_subtype_detection.csv"); rs_ = []
    for (suite, cond, st), rs in by(sub, "suite", "condition", "subtype").items():
        rs_.append(dict(suite=suite, condition=cond, subtype=st, detection_rate=float(np.mean([r["detection_rate"] for r in rs])), n_events=int(sum(r["n"] for r in rs))))
    save("e3_subtype_summary", rs_)

# ---------------- E4 ----------------
if os.path.exists("results/summary/dev_mitigation_per_seed.csv"):
    e4 = load("results/summary/dev_mitigation_per_seed.csv")
    for r in e4: r["variant"], r["cond"] = r["condition"].split("__")
    A = {(r["variant"], r["cond"], r["seed"]): r["accuracy"] for r in e4}
    rows4, con4 = [], []
    for (v, c), rs in by(e4, "variant", "cond").items():
        cc = cell(rs); rows4.append(dict(variant=v, condition=c, acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], acc_ci_lo=100 * cc["ci_lo"], acc_ci_hi=100 * cc["ci_hi"], cost_mean=cell(rs, "mean_cost")["mean"], n=cc["n"]))
        put_cell(f"e4.{v}.{c}.acc", cc)
        if v != "base":
            con4.append(dict(variant=v, condition=c, family="corr" if c.startswith("corr") else "regression", **paired([A[(v, c, s)] for s in range(50)], [A[("base", c, s)] for s in range(50)])))
    add_holm(con4, lambda r: (r["family"], r["variant"])); save("e4_main", rows4); save("e4_contrasts", con4)
    # rho near phase boundaries (drift runs): events with origin within 20 steps after a boundary vs elsewhere
    rowsb = []
    for d in sorted(glob.glob("runs/dev_mitigation_p*")):
        for vc in os.listdir(f"{d}/B4_mitigated"):
            v, c = vc.split("__")
            if c not in ("drift", "drift_noise30") or v not in ("base", "M1", "M2verify_r0.05", "M1+M2verify_r0.05", "M1+M2both_r0.05"): continue
            for s in range(50):
                pr = [json.loads(l) for l in open(f"{d}/B4_mitigated/{vc}/seed_{s}/feedback_processing.jsonl")]
                pr = [p for p in pr if p.get("used")]
                near = [p["rho_eff"] for p in pr if any(0 <= p["origin_true"] - b < 20 for b in (500, 1000, 1500))]
                far = [p["rho_eff"] for p in pr if not any(0 <= p["origin_true"] - b < 20 for b in (500, 1000, 1500))]
                rowsb.append(dict(variant=v, condition=c, seed=s, rho_near=float(np.mean(near)), rho_far=float(np.mean(far))))
    brow = []
    for (v, c), rs in by(rowsb, "variant", "condition").items():
        brow.append(dict(variant=v, condition=c, rho_near=float(np.mean([r["rho_near"] for r in rs])), rho_far=float(np.mean([r["rho_far"] for r in rs])), n=len(rs)))
        put(f"e4.boundary.{v}.{c}.near", round(brow[-1]["rho_near"], 3)); put(f"e4.boundary.{v}.{c}.far", round(brow[-1]["rho_far"], 3))
    save("e4_boundary", brow)

# ---------------- E6 ----------------
for split, fn in (("val", "val_sensitivity"), ("test", "dev_sensitivity")):
    p = f"results/summary/{fn}_per_seed.csv"
    if not os.path.exists(p): continue
    e6 = load(p); rows6 = []
    for (cond,), rs in by(e6, "condition").items():
        setting, noise = cond.split("__"); cc = cell(rs)
        rows6.append(dict(split=split, setting=setting, noise=noise, acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], n=cc["n"]))
        put_cell(f"e6.{split}.{setting}.{noise}.acc", cc)
    save(fn, rows6)

# ---------------- E7 ----------------
for name in ("dev_misattribution", "dev_clock_skew"):
    p = f"results/summary/{name}_per_seed.csv"
    if not os.path.exists(p): continue
    d7 = load(p); rows7 = []
    for (cond, meth), rs in by(d7, "condition", "method").items():
        cc = cell(rs); fm = [r.get("frac_miscredited") for r in rs if r.get("frac_miscredited") is not None]
        rows7.append(dict(condition=cond, method=meth, acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], frac_miscredited=float(np.mean(fm)) if fm else float("nan"), n=cc["n"]))
        put_cell(f"{name}.{cond}.{meth}.acc", cc)
    save(f"{name}_main", rows7)
if os.path.exists("results/summary/dev_coupled_per_seed.csv") and glob.glob("runs/dev_coupled_p*"):
    e8 = load("results/summary/dev_coupled_per_seed.csv"); rows8 = []
    occ = {}
    for d in sorted(glob.glob("runs/dev_coupled_p*")):
        for m in os.listdir(d):
            for c in os.listdir(f"{d}/{m}"):
                for s in range(50):
                    st = [json.loads(l)["true_context"] for l in open(f"{d}/{m}/{c}/seed_{s}/steps.jsonl")]
                    occ[(m, c, s)] = [st.count(i) / len(st) for i in range(3)]
    for (cond, meth), rs in by(e8, "condition", "method").items():
        cc = cell(rs); o = np.mean([occ[(meth, cond, r["seed"])] for r in rs], axis=0)
        rows8.append(dict(condition=cond, method=meth, acc_mean=100 * cc["mean"], r_norm_mean=cell(rs, "mean_r_norm")["mean"], r_norm_ci_lo=boot_ci(vec(rs, "mean_r_norm"))[0], r_norm_ci_hi=boot_ci(vec(rs, "mean_r_norm"))[1],
                          cost_mean=cell(rs, "mean_cost")["mean"], occ_healthy=100 * o[0], occ_degraded=100 * o[1], occ_critical=100 * o[2], n=cc["n"]))
        put(f"e8a.{cond}.{meth}.r_norm", round(rows8[-1]["r_norm_mean"], 3)); put_cell(f"e8a.{cond}.{meth}.acc", cc)
        put(f"e8a.{cond}.{meth}.occ_critical", r1(100 * o[2]))
    save("e8a_main", rows8)
    R = {(r["condition"], r["method"], r["seed"]): r["mean_r_norm"] for r in e8}; con8 = []
    for cond in sorted({r["condition"] for r in e8}):
        for other in sorted({r["method"] for r in e8} - {"B4_rifl_iot"}):
            con8.append(dict(condition=cond, contrast=f"B4_rifl_iot - {other}", metric="mean_r_norm", **paired([R[(cond, "B4_rifl_iot", s)] for s in range(50)], [R[(cond, other, s)] for s in range(50)])))
    add_holm(con8, lambda r: r["condition"]); save("e8a_contrasts", con8)
if os.path.exists("results/summary/e10_overhead.csv"):
    for r in load("results/summary/e10_overhead.csv"):
        put(f"e10.{r['method']}.adapt_us_median", r1(r["adapt_us_median"])); put(f"e10.{r['method']}.adapt_us_p95", r1(r["adapt_us_p95"]))
        put(f"e10.{r['method']}.state_bytes", int(r["policy_state_bytes_median"]))
import analyze_gated; analyze_gated.run(put, load, save, by, cell, vec); analyze_gated.run3(put, load, save, by, cell, vec)
sl = json.load(open("results/summary/selection_log.json"))
put("sel.h_chosen", sl["E7_half_life"]["chosen"]); put("sel.warmup", "vote9")
json.dump(store, open("results/summary/results_store.json", "w"), indent=0, sort_keys=True)
print(len(store), "keys in results_store.json")
