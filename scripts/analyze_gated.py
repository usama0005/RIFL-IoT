"""Analysis of the gated-learner experiments (dev_gated, dev_ablation_gated). Imported by analyze_dev.py: analyze_gated.run(put, load, save, by, cell, vec)."""
import os
import numpy as np
from statlib import r1, boot_ci, paired, add_holm

FAM = lambda c: ("adversary" if c.startswith("targeted") else "ref" if c.endswith("_ref") else "corr" if c.startswith(("corr", "symrep")) else
                 "drift" if c.startswith("drift") else "delay_missing" if c.startswith(("delay", "miss")) else "noise")
PAIRS = [("B4_plus", "B0_vote"), ("B4_plus", "B0_vanilla"), ("B4_plus", "B2_plus"), ("B4_plus", "B5_plus"), ("B4_plus", "B4_rifl_iot"),
         ("B4_rifl_iot", "B0_vote"), ("B4_rifl_iot", "B2_naive"), ("B4_rifl_iot", "B5_blind_mask"), ("B4_rifl_iot", "B0_vanilla"),
         ("B4_plus", "E5_ucb1"), ("B4_plus", "E5_swucb"), ("B4_plus", "E5_ucb_rho"), ("B4_plus", "E5_ts_rho"), ("B4_plus", "E5_exp3p"), ("B4_plus", "E5_barbar"), ("B4_plus", "E5_mlaae")]

def run(put, load, save, by, cell, vec):
    if os.path.exists("results/summary/dev_gated_per_seed.csv"):
        pt = load("results/summary/dev_gated_per_seed.csv"); rows = []
        for (c, m), rs in by(pt, "condition", "method").items():
            cc = cell(rs); rows.append(dict(condition=c, method=m, family=FAM(c), n=cc["n"], acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], acc_median=100 * cc["median"], acc_iqr=100 * cc["iqr"],
                                            acc_ci_lo=100 * cc["ci_lo"], acc_ci_hi=100 * cc["ci_hi"], n_fail_lt70=int((vec(rs) < 0.7).sum()), cost_mean=cell(rs, "mean_cost")["mean"], regret_mean=cell(rs, "exp_regret")["mean"]))
            put(f"plus.{c}.{m}.acc.mean", r1(100 * cc["mean"])); put(f"plus.{c}.{m}.acc.sd", r1(100 * cc["sd"])); put(f"plus.{c}.{m}.nfail", int((vec(rs) < 0.7).sum()))
        save("plus_main", rows)
        v = {r["seed"]: r["accuracy"] for r in pt if r["condition"] == "clean" and r["method"] == "B0_vote"}
        bad = [sd for sd in range(50) if v[sd] < 0.8]; put("plus.votefail.n", len(bad)); put("plus.votefail.seeds", " ".join(map(str, bad)))
        for m in ("B0_vote", "B0_vanilla", "B2_naive", "B4_rifl_iot", "B2_plus", "B4_plus"):
            a = {r["seed"]: r["accuracy"] for r in pt if r["condition"] == "clean" and r["method"] == m}
            put(f"plus.votefail.{m}.bad", r1(100 * np.mean([a[sd] for sd in bad]))); put(f"plus.votefail.{m}.good", r1(100 * np.mean([a[sd] for sd in range(50) if sd not in bad])))
        A = {(r["condition"], r["method"], r["seed"]): r["accuracy"] for r in pt}; conds = sorted({r["condition"] for r in pt}); con = []
        for c in conds:
            for a, b in PAIRS:
                if (c, a, 0) in A and (c, b, 0) in A:
                    con.append(dict(condition=c, family=FAM(c), contrast=f"{a} - {b}", **paired([A[(c, a, s)] for s in range(50)], [A[(c, b, s)] for s in range(50)])))
        add_holm(con, lambda r: (r["family"], r["contrast"])); save("plus_contrasts", con)
    if os.path.exists("results/summary/dev_ablation_gated_per_seed.csv"):
        ab = load("results/summary/dev_ablation_gated_per_seed.csv")
        for r in ab: r["variant"], r["cond"] = r["condition"].split("__")
        rows = []
        for (v, c, m), rs in by(ab, "variant", "cond", "method").items():
            cc = cell(rs); rows.append(dict(variant=v, condition=c, method=m, n=cc["n"], acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], acc_ci_lo=100 * cc["ci_lo"], acc_ci_hi=100 * cc["ci_hi"]))
            put(f"ablate.{v}.{c}.{m}.acc.mean", r1(100 * cc["mean"]))
        save("dev_ablation_gated", rows)


def run3(put, load, save, by, cell, vec):
    """Vote-anchor variant, window-variance detector, skew/misattribution of the gated learners, selection summaries."""
    import json
    sl = json.load(open("results/summary/selection_log.json"))
    if "INC_SELECTION" in sl: put("sel.inc.best_score", r1(100 * sl["INC_SELECTION"]["score"])); put("sel.inc.ref_score", r1(100 * sl["INC_SELECTION"]["reference_round2_score"]))
    if "VOTEANCHOR_SELECTION" in sl: put("sel.vote.best_score", r1(100 * sl["VOTEANCHOR_SELECTION"]["score"])); put("sel.vote.ref_score", r1(100 * sl["VOTEANCHOR_SELECTION"]["reference"]))
    if os.path.exists("results/summary/dev_vote_per_seed.csv"):
        vt = load("results/summary/dev_vote_per_seed.csv"); pt = load("results/summary/dev_gated_per_seed.csv"); rows = []
        for (c, m), rs in by(vt, "condition", "method").items():
            cc = cell(rs); rows.append(dict(condition=c, method=m, family=FAM(c), n=cc["n"], acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], acc_ci_lo=100 * cc["ci_lo"], acc_ci_hi=100 * cc["ci_hi"]))
            put(f"vote.{c}.{m}.acc.mean", r1(100 * cc["mean"])); put(f"vote.{c}.{m}.acc.sd", r1(100 * cc["sd"]))
        save("vote_main", rows)
        A = {(r["condition"], r["method"], r["seed"]): r["accuracy"] for r in vt + pt}; con = []
        for c in sorted({r["condition"] for r in vt}):
            for a, b in [("B4_vote", "B0_vote"), ("B4_vote", "B4_plus"), ("B4_vote", "B2_vote"), ("B4_vote", "B5_vote"), ("B4_vote", "B0_vanilla")]:
                if (c, b, 0) in A and (c, a, 0) in A:
                    con.append(dict(condition=c, family=FAM(c), contrast=f"{a} - {b}", **paired([A[(c, a, s)] for s in range(50)], [A[(c, b, s)] for s in range(50)])))
        add_holm(con, lambda r: (r["family"], r["contrast"])); save("vote_contrasts", con)
    if os.path.exists("results/summary/dev_gated_skew_per_seed.csv"):
        sk = load("results/summary/dev_gated_skew_per_seed.csv"); rows = []
        for (c, m), rs in by(sk, "condition", "method").items():
            cc = cell(rs); fm = [r["frac_miscredited"] for r in rs if r.get("frac_miscredited") is not None]
            rows.append(dict(condition=c, method=m, n=cc["n"], acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], frac_miscredited=float(np.mean(fm)) if fm else float("nan")))
            put(f"skew2.{c}.{m}.acc.mean", r1(100 * cc["mean"]))
        save("dev_gated_skew_main", rows)
    if os.path.exists("results/summary/dev_ablation_per_seed.csv"):
        ac = load("results/summary/dev_ablation_per_seed.csv")
        for r in ac: r["variant"], r["cond"] = r["condition"].split("__")
        rows = []
        for (v, c, m), rs in by(ac, "variant", "cond", "method").items():
            cc = cell(rs); rows.append(dict(components=v, condition=c, method=m, n=cc["n"], acc_mean=100 * cc["mean"], acc_sd=100 * cc["sd"], acc_ci_lo=100 * cc["ci_lo"], acc_ci_hi=100 * cc["ci_hi"]))
            put(f"comp.{v}.{c}.{m}.acc.mean", r1(100 * cc["mean"]))
        save("ablate_components", rows)
    if os.path.exists("results/summary/dev_detection_per_seed.csv") and os.path.isdir("runs/dev_detection_p0"):
        import glob, sys
        sys.path.insert(0, "scripts"); import detection_metrics as E
        rows = []; acc = {}
        for r in load("results/summary/dev_detection_per_seed.csv"): acc.setdefault((r["condition"], r["method"]), []).append(100 * r["accuracy"])
        for c in ["clean", "noise30", "mixedhard_30", "jitter_stuck_30", "stuck_jitter0.05_30", "inrange_shift_30", "channelB_indep_30", "rigfault_30", "independent_both_50", "corr30"]:
            row = dict(condition=c)
            for v in ("detoff", "deton"):
                ms = [E.run_metrics(f"{dd}/seed_{sd}")[0] for dd in glob.glob(f"runs/dev_detection_p*/B4_rifl_iot/{v}__{c}") for sd in range(50)]
                for k in ("auroc", "detection_rate", "fpr_clean"):
                    vv = [m[k] for m in ms if m[k] == m[k]]; row[f"{k}_{v}"] = float(np.mean(vv)) if vv else float("nan")
                row[f"acc_B4plus_{v}"] = float(np.mean(acc[(f"{v}__{c}", "B4_plus")]))
            rows.append(row)
            for k in ("auroc", "detection_rate", "fpr_clean"):
                for v in ("detoff", "deton"): put(f"det3.{c}.{v}.{k}", round(row[f"{k}_{v}"], 3) if row[f"{k}_{v}"] == row[f"{k}_{v}"] else "nan")
        save("det_upgrade", rows)
