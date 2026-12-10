"""E9: writes every LaTeX table (results/latex/*.tex), every figure (results/figures/*.pdf), the \\res{key} macro
file and figure captions, from results/summary only. Run scripts/analyze_dev.py first. One rounding rule (statlib.r1)."""
import csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from statlib import r1, boot_ci

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7, "axes.labelsize": 7,
                     "legend.fontsize": 6, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
W1, W2 = 3.5, 7.16
COL = {"B0_vanilla": "#7f7f7f", "B2_naive": "#0072B2", "B5_blind_mask": "#E69F00", "B4_rifl_iot": "#D55E00", "B4_hinf": "#8B1A1A",
       "E5_ucb_rho": "#009E73", "E5_ucb_delay": "#56B4E9", "E5_ts_rho": "#CC79A7", "E5_swucb": "#999933"}
LAB = {"B0_vanilla": "B0", "B2_naive": "B2", "B5_blind_mask": "B5", "B4_rifl_iot": "B4 ($h{=}10$)", "B4_hinf": "B4 ($h{=}\\infty$)",
       "E5_ucb_rho": "UCB+$\\rho$", "E5_ucb_delay": "UCB", "E5_ts_rho": "TS+$\\rho$", "E5_swucb": "SW-UCB", "E5_ts": "TS", "E5_ucb1": "UCB1",
       "E5_exp3p": "Exp3.P", "E5_barbar": "BARBAR", "B2_omega0": "B2 $\\omega{=}0$", "B4_omega0": "B4 $\\omega{=}0$", "B2_noLLM": "B2 no-LLM", "B4_noLLM": "B4 no-LLM"}
def load(p):
    rows = list(csv.DictReader(open(p)))
    for r in rows:
        for k, v in r.items():
            try: r[k] = float(v) if v not in ("", None) else None
            except ValueError: pass
        if "seed" in r and r["seed"] is not None: r["seed"] = int(r["seed"])
    return rows
def T(name): return load(f"results/tables/{name}.csv")
def tex(name, s): open(f"results/latex/{name}.tex", "w").write(s)
def f1(x): return f"{r1(x):.1f}"
CAP = {}
def save(fig, name, caption):
    fig.savefig(f"results/figures/{name}.pdf", bbox_inches="tight"); plt.close(fig); CAP[name] = caption

CONDS = ["clean", "noise10", "noise30", "noise50", "corr10", "corr30", "corr50", "symrep100", "conflict30", "miss10", "miss30", "miss50",
         "delay1", "delay5", "delay10", "delay20", "drift", "drift_noise30", "drift_delay10"]
NICE = {c: c.replace("noise", "noise ").replace("corr", "corr ").replace("symrep", "sym. ").replace("conflict", "conflict ").replace("miss", "miss ").replace("delay", "delay ").replace("drift_noise30", "drift+noise 30").replace("drift_delay10", "drift+delay 10").replace("_", " ") for c in CONDS}
store = json.load(open("results/summary/results_store.json"))

# ---------------- tables ----------------
main = T("e2_main"); M = {(r["view"], r["condition"], r["method"]): r for r in main}
def main_table(view, methods, name, cap):
    rows = []
    for c in CONDS:
        cells = []
        best = max(M[(view, c, m)]["acc_mean"] for m in methods if (view, c, m) in M)
        for m in methods:
            r = M.get((view, c, m))
            if r is None: cells.append("--"); continue
            s = f"{f1(r['acc_mean'])}$\\pm${f1(r['acc_sd'])}"
            cells.append(f"\\textbf{{{s}}}" if r["acc_mean"] == best else s)
        rows.append(f"{NICE[c]} & " + " & ".join(cells) + " \\\\")
    n = int(M[(view, "clean", methods[0])]["n"])
    hdr = " & ".join(LAB[m] for m in methods)
    tex(name, "\\begin{tabular}{l" + "c" * len(methods) + "}\\hline\nCondition & " + hdr + " \\\\\\hline\n" + "\n".join(rows) + f"\n\\hline\\end{{tabular}}\n% {cap}; n={n} seeds\n")
main_table("vote_all", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot", "B4_hinf"], "tab_main_vote", "vote-prior learner")
main_table("base_all", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"], "tab_main_base_all", "base learner, all seeds")
main_table("base_excl10", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"], "tab_main_base_excl10", "base learner, 10 lock-in seeds excluded")
# statistics table (E2 suite, v2)
st = [r for r in load("results/summary/contrasts.csv") if r["view"] == "vote_all" and r["metric"] == "accuracy" and r["suite"] == "e2"]
rows = []
for r in st:
    rows.append(f"{NICE[r['condition']]} & {r['contrast'].split(' - ')[1][:6]} & {r1(100*r['mean_diff']):+.1f} [{r1(100*r['ci_lo']):+.1f}, {r1(100*r['ci_hi']):+.1f}] & {r['p_wilcoxon_holm']:.3f} & {r['cohen_dz']:.2f} & {int(r['wins'])}/{int(r['ties'])}/{int(r['losses'])} \\\\")
tex("tab_stats_v2", "\\begin{tabular}{llcccc}\\hline\nCondition & vs & $\\Delta$ acc (pp) [95\\% CI] & Holm $p$ & $d_z$ & W/T/L \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% B4 minus other, paired, n=50, bootstrap 10k, Wilcoxon p Holm-adjusted within table family\n")
# cost/regret
rows = []
for c in CONDS:
    rows.append(f"{NICE[c]} & " + " & ".join(f"{M[('vote_all', c, m)]['cost_mean']:.2f} / {r1(M[('vote_all', c, m)]['regret_mean']):.1f}" for m in ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"]) + " \\\\")
tex("tab_cost_regret", "\\begin{tabular}{lcccc}\\hline\nCondition & B0 & B2 & B5 & B4 \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% mean cost per step / cumulative expected regret, n=50\n")
# E5
e5 = {(r["condition"], r["method"]): r for r in T("e5_main")}
for c in CONDS:
    for m in ("B2_naive", "B4_rifl_iot"): e5[(c, m)] = M[("vote_all", c, m)]
ms5 = ["B2_naive", "B4_rifl_iot", "B2_omega0", "B4_omega0", "B2_noLLM", "B4_noLLM", "E5_ucb1", "E5_ucb_delay", "E5_swucb", "E5_ts", "E5_exp3p", "E5_barbar", "E5_ucb_rho", "E5_ts_rho"]
cs5 = ["clean", "noise10", "noise30", "noise50", "corr30", "conflict30", "miss50", "delay10", "delay20", "drift", "drift_noise30"]
rows = [f"{NICE[c]} & " + " & ".join(f1(e5[(c, m)]["acc_mean"]) for m in ms5) + " \\\\" for c in cs5]
tex("tab_e5_baselines", "\\resizebox{\\textwidth}{!}{\\begin{tabular}{l" + "c" * len(ms5) + "}\\hline\nCond. & " + " & ".join(LAB[m] for m in ms5) + " \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}}\n% accuracy %, n=50 development seeds, hyperparameters frozen on validation seeds 100-149\n")
# E3
e3 = {(r["condition"], r["method"]): r for r in T("e3_main")}; det = {(r["suite"], r["condition"]): r for r in T("e3_detection_summary")}
rows = []
for c, lab in [("noise30", "mixed (matched)"), ("mixedhard_30", "mixed-hard"), ("inrange_shift_30", "in-range shift"), ("jitter_stuck_30", "jittered stuck"), ("channelB_indep_30", "channel B indep."), ("independent_both_30", "both indep."), ("rigfault_30", "rig-fault model")]:
    if c == "noise30": a = [M[("vote_all", "noise30", m)]["acc_mean"] for m in ("B2_naive", "B5_blind_mask", "B4_rifl_iot")]; d = det[("e2matched", "noise30")]
    else: a = [e3[(c, m)]["acc_mean"] for m in ("B2_naive", "B5_blind_mask", "B4_rifl_iot")]; d = det[("e3", c)]
    rows.append(f"{lab} & " + " & ".join(f1(x) for x in a) + f" & {d['auroc']:.2f} & {f1(100*d['detection_rate'])} & {f1(100*d['fpr_clean'])} & {f1(100*d['f1'])} & {d['ece']:.2f} & {f1(100*d['frac_corrupted_pass_rho1'])} \\\\")
tex("tab_e3_suites", "\\begin{tabular}{lccccccccc}\\hline\nSuite (30\\%) & B2 & B5 & B4 & AUROC & Det.\\% & FPR\\% & F1\\% & ECE & Pass\\% \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy % and B4 detection metrics, n=50\n")
# E4
e4 = {(r["variant"], r["condition"]): r for r in T("e4_main")}; vs4 = ["base", "M1", "M2verify_r0.01", "M2verify_r0.02", "M2verify_r0.05", "M2trust_r0.01", "M2trust_r0.02", "M2trust_r0.05", "M1+M2verify_r0.05", "M1+M2both_r0.05"]
cs4 = ["corr10", "corr30", "corr50", "clean", "noise30", "noise50", "drift", "drift_noise30"]
rows = [f"{v.replace('_', ' ')} & " + " & ".join(f1(e4[(v, c)]["acc_mean"]) for c in cs4) + " \\\\" for v in vs4]
tex("tab_e4_mitigation", "\\begin{tabular}{l" + "c" * len(cs4) + "}\\hline\nVariant & " + " & ".join(NICE[c] for c in cs4) + " \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy %, n=50 development seeds; M2trust/M1+M2both violate the validation regression budget\n")
# E6
t6 = {(r["setting"], r["noise"]): r for r in T("dev_sensitivity")}; v6 = {(r["setting"], r["noise"]): r for r in T("val_sensitivity")}
sets = ["range-0.1_1.1", "range-0.2_1.2", "range-0.3_1.3", "range-0.5_1.5", "tau0.3", "tau0.4", "tau0.5", "tau0.6", "tau0.7", "kappa0.0", "kappa0.1", "kappa0.2", "kappa0.35", "kappa0.5", "alpha0.01", "alpha0.02", "alpha0.04", "alpha0.08", "omega0.0", "omega0.25", "omega0.5", "omega0.75"]
rows = [f"{s} & " + " & ".join(f"{f1(v6[(s, n)]['acc_mean'])} / {f1(t6[(s, n)]['acc_mean'])}" for n in ("clean", "noise30", "noise50")) + " \\\\" for s in sets]
tex("tab_e6_sensitivity", "\\begin{tabular}{lccc}\\hline\nSetting & clean (val/test) & noise 30 & noise 50 \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% B4 accuracy %, validation seeds 100-149 / development seeds 0-49, n=50 each\n")
# E7
m7 = {(r["condition"], r["method"]): r for r in T("dev_misattribution_main")}; rows = []
for rate in ("0", "0.02", "0.05", "0.1", "0.2", "0.3"):
    rows.append(f"{rate} & " + " & ".join(f"{f1(m7[(f'mis{rate}_d{D}_h0', 'B2_naive')]['acc_mean'])} / {f1(m7[(f'mis{rate}_d{D}_h0', 'B4_rifl_iot')]['acc_mean'])} / {f1(m7[(f'mis{rate}_d{D}_h10', 'B4_rifl_iot')]['acc_mean'])}" for D in (5, 10, 20)) + " \\\\")
tex("tab_e7_misattribution", "\\begin{tabular}{lccc}\\hline\nRate/step & delay 5 & delay 10 & delay 20 \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy %: B2 / B4 ($h{=}\\infty$, chosen) / B4 ($h{=}10$), n=50\n")
s7 = {(r["condition"], r["method"]): r for r in T("dev_clock_skew_main")}; rows = []
for mode in ("offset1", "offset-1", "offset2", "offset-2", "offset5", "offset-5", "jitter1", "jitter2", "jitter5", "latency0"):
    rows.append(f"{mode} & " + " & ".join(f"{f1(s7[(f'skew_{mode}_d{D}_h0', 'B2_naive')]['acc_mean'])} / {f1(s7[(f'skew_{mode}_d{D}_h0', 'B4_rifl_iot')]['acc_mean'])} / {f1(s7[(f'skew_{mode}_d{D}_h10', 'B4_rifl_iot')]['acc_mean'])} ({f1(100*s7[(f'skew_{mode}_d{D}_h0', 'B2_naive')]['frac_miscredited'])}\\%)" for D in (5, 10)) + " \\\\")
tex("tab_dev_clock_skew", "\\begin{tabular}{lcc}\\hline\nSkew & delay 5 & delay 10 \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy %: B2 / B4 ($h{=}\\infty$) / B4 ($h{=}10$) (fraction mis-credited), n=50\n")
# E8a
e8 = {(r["condition"], r["method"]): r for r in T("e8a_main")}
ms8 = ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot", "E5_ucb_delay", "E5_ucb_rho", "E5_swucb"]
rows = [f"{c} & " + " & ".join(f"{e8[(c, m)]['r_norm_mean']:.3f}" for m in ms8) + " \\\\" for c in ("clean", "noise30", "noise50", "corr30")]
tex("tab_e8a_coupled", "\\begin{tabular}{l" + "c" * len(ms8) + "}\\hline\nCond. & " + " & ".join(LAB[m] for m in ms8) + " \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% mean normalised reward, coupled environment, n=50, common random numbers\n")
rows = [f"{r['method']} & {r1(float(r['adapt_us_median'])):.1f} & {r1(float(r['adapt_us_p95'])):.1f} & {r1(float(r['feedback_us_median'])):.1f} & {int(float(r['policy_state_bytes_median']))} \\\\" for r in load("results/summary/e10_overhead.csv")]
tex("tab_e10_overhead", "\\begin{tabular}{lcccc}\\hline\nMethod & adapt. median ($\\mu$s) & p95 & feedback median & state (B) \\\\\\hline\n" + "\n".join(rows).replace("_", "\\_") + "\n\\hline\\end{tabular}\n% per-step wall clock excluding the LLM call, 5 seeds x 1000 steps\n")

# ---------------- figures ----------------
def per_seed(rows, key, val="accuracy"):
    d = defaultdict(list)
    for r in rows: d[key(r)].append(100 * r[val] if val == "accuracy" else r[val])
    return d
e2 = load("results/summary/e2_per_seed.csv"); e2b = load("results/summary/dev_main_hinf_per_seed.csv"); e5s = load("results/summary/e5_per_seed.csv")
for r in e2b: r["method"], r["arm"] = "B4_hinf", "vote"
V2 = per_seed([r for r in e2 + e2b + e5s if r["arm"] == "vote"], lambda r: (r["condition"], r["method"]))
def line_ci(ax, xs, conds, m, **kw):
    mu = [np.mean(V2[(c, m)]) for c in conds]; ci = np.array([boot_ci(V2[(c, m)]) for c in conds])
    ax.errorbar(xs, mu, yerr=[np.array(mu) - ci[:, 0], ci[:, 1] - np.array(mu)], capsize=1.5, lw=1, ms=3, label=LAB[m], color=COL.get(m), **kw)
# Fig 1 mixed corruption
fig, ax = plt.subplots(figsize=(W1, 2.5)); cs = ["clean", "noise10", "noise30", "noise50"]; xs = [0, 10, 30, 50]
for m in ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_hinf", "E5_ucb_rho"]: line_ci(ax, xs, cs, m, marker="o")
ax.set_xlabel("Mixed corruption rate (%)"); ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, ncol=2); ax.set_xticks(xs)
save(fig, "fig_mixed_corruption", "Accuracy under mixed independent corruption; mean over n=50 development seeds, error bars 95\\% bootstrap CI (10k resamples). Vote-prior learner ($k{=}9$).")
# Fig 2 negative controls + mitigation
e4s = load("results/summary/dev_mitigation_per_seed.csv")
for r in e4s: r["variant"], r["cond"] = r["condition"].split("__")
E4 = per_seed(e4s, lambda r: (r["variant"], r["cond"]))
fig, ax = plt.subplots(figsize=(W2, 2.6)); vs = ["base", "M1", "M2verify_r0.05", "M2trust_r0.05", "M1+M2verify_r0.05", "M1+M2both_r0.05"]
cs = ["corr10", "corr30", "corr50"]; wd = 0.13
for i, v in enumerate(vs):
    mu = np.array([np.mean(E4[(v, c)]) for c in cs]); ci = np.array([boot_ci(E4[(v, c)]) for c in cs])
    ax.bar(np.arange(3) + (i - 2.5) * wd, mu, wd, yerr=[mu - ci[:, 0], ci[:, 1] - mu], capsize=1, label=v.replace("_", " "), color=plt.cm.tab10(i), error_kw={"lw": 0.6})
b0 = np.mean([V2[(c, "B0_vanilla")] for c in cs], axis=1)
for j, c in enumerate(cs): ax.hlines(np.mean(V2[(c, "B0_vanilla")]), j - 0.45, j + 0.45, colors="k", ls="--", lw=0.8, label="B0 (no learning)" if j == 0 else None)
ax.set_xticks(range(3)); ax.set_xticklabels(["corr 10%", "corr 30%", "corr 50%"]); ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, ncol=4, fontsize=5.5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
save(fig, "fig_correlated_mitigation", "Correlated corruption with add-on reliability terms (M1 history check, M2 trusted reference at 5\\%); n=50 development seeds, 95\\% bootstrap CI. M2trust and M1+M2both exceed the 1-point regression budget on validation.")
# Fig 3 drift rolling accuracy from per-step logs
if glob.glob("runs/dev_main*/*"):
    def rolling(method, cond, win=100):
        acc = []
        for s in range(50):
            f = glob.glob(f"runs/dev_main_hinf_p*/B4_rifl_iot/{cond}/seed_{s}/steps.jsonl")[0] if method == "B4_hinf" else f"runs/dev_main/{method}/vote_{cond}/seed_{s}/steps.jsonl"
            c = np.array([json.loads(l)["correct"] for l in open(f)], float)
            acc.append(np.convolve(c, np.ones(win) / win, mode="valid"))
        return np.array(acc)
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.4), sharey=True)
    for ax, cond, ttl in zip(axs, ["drift", "drift_noise30"], ["Drift", "Drift + noise 30%"]):
        for m in ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_hinf"]:
            a = rolling(m, cond); mu = 100 * a.mean(0); rng = np.random.default_rng(0)
            bs = 100 * np.array([a[rng.integers(0, 50, 50)].mean(0) for _ in range(1000)]); lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
            x = np.arange(len(mu)) + 99; ax.plot(x, mu, color=COL[m], lw=0.9, label=LAB[m]); ax.fill_between(x, lo, hi, color=COL[m], alpha=0.2, lw=0)
        for b in (500, 1000, 1500): ax.axvline(b, color="k", lw=0.4, ls=":")
        ax.set_title(ttl, fontsize=7); ax.set_xlabel("Step")
    axs[0].set_ylabel("Rolling accuracy, window 100 (%)"); axs[0].legend(frameon=False, ncol=2)
    save(fig, "fig_drift_rolling", "Rolling accuracy (window 100) from per-step logs, mean over n=50 development seeds with 95\\% bootstrap CI band; dotted lines mark phase boundaries.")
else:
    print('fig_drift_rolling: needs the per-step logs in runs/ (shipped figure kept)')
# Fig 4 failure analysis
if glob.glob("runs/dev_main/*"):
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2))
    for ax, arm, ttl in zip(axs[:2], ["base", "vote"], ["Base learner", "Vote prior"]):
        for m in ["B2_naive", "B4_rifl_iot"]:
            v = [100 * r["accuracy"] for r in e2 if r["arm"] == arm and r["condition"] == "clean" and r["method"] == m]
            ax.hist(v, bins=np.arange(50, 101, 2.5), alpha=0.6, color=COL[m], label=LAB[m])
        ax.axvline(70, color="k", ls="--", lw=0.6); ax.set_title(ttl, fontsize=7); ax.set_xlabel("Clean accuracy (%)"); ax.legend(frameon=False)
    axs[0].set_ylabel("Seeds (n=50)")
    for seed, ls, lab in [(5, "-", "failed seed 5"), (0, "--", "healthy seed 0")]:
        pa = [json.loads(l)["agent_state"].get("degraded") for l in open(f"runs/dev_main/B2_naive/base_clean/seed_{seed}/steps.jsonl")]
        vis = [p for p in pa if p is not None]
        axs[2].plot([p[2] for p in vis], ls, color=COL["B2_naive"], label=f"$p(A2)$ {lab}"); axs[2].plot([p[3] for p in vis], ls, color=COL["B5_blind_mask"], label=f"$p(A3)$ {lab}")
    axs[2].set_xlabel("Step"); axs[2].set_ylabel("Degraded-context policy"); axs[2].legend(frameon=False, fontsize=5)
    save(fig, "fig_failure_analysis", "Left/middle: clean accuracy histograms without and with the vote prior (n=50 development seeds, B2 and B4); right: Degraded-context policy trace for a failed and a healthy seed (B2, base learner).")
else:
    print('fig_failure_analysis: needs the per-step logs in runs/ (shipped figure kept)')
# Fig 5 severity sweeps
e3s = load("results/summary/dev_severity_per_seed.csv"); E3 = per_seed(e3s, lambda r: (r["condition"], r["method"])); D3 = {(r["suite"], r["condition"]): r for r in T("e3_detection_summary")}
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3))
for ax, (kind, vals, xl) in zip(axs, [("add_spike", [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5], "Additive spike magnitude"), ("stuck_jitter", [0, 0.005, 0.01, 0.02, 0.05], "Stuck-sensor jitter $\\sigma$"), ("shift", [0.1, 0.2, 0.3, 0.5], "In-range shift magnitude")]):
    cn = [f"sweep_{kind}_{v}" for v in vals]
    for m in ["B2_naive", "B5_blind_mask", "B4_rifl_iot"]:
        mu = np.array([np.mean(E3[(c, m)]) for c in cn]); ci = np.array([boot_ci(E3[(c, m)]) for c in cn])
        ax.errorbar(vals, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=COL[m], marker="o", ms=2.5, lw=0.9, capsize=1, label=LAB[m])
    ax2 = ax.twinx(); ax2.plot(vals, [100 * D3[("e3", c)]["detection_rate"] for c in cn], "k:", lw=1, label="B4 detection rate"); ax2.set_ylim(0, 105); ax2.spines["right"].set_visible(True)
    ax.set_xlabel(xl)
axs[0].set_ylabel("Accuracy (%)"); axs[2].twinx().set_ylabel("Detection rate (%)"); axs[0].legend(frameon=False, fontsize=5)
save(fig, "fig_severity_sweeps", "Accuracy (B2/B5/B4 with $h{=}10$; no $h{=}\\infty$ run exists for this suite, left axis) and B4 detection rate (dotted, right axis) versus corruption severity at 30\\% corruption; n=50 development seeds, 95\\% bootstrap CI.")
# Fig 6 sensitivity heatmap
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.5)); taus = [0.3, 0.4, 0.5, 0.6, 0.7]; kaps = [0.0, 0.1, 0.2, 0.35, 0.5]
for ax, (src, ttl) in zip(axs, [(v6, "Validation (seeds 100-149)"), (t6, "Test (seeds 0-49)")]):
    H = np.array([[src[(f"hm_tau{t}_kappa{k}", "noise50")]["acc_mean"] for k in kaps] for t in taus])
    im = ax.imshow(H, cmap="viridis", vmin=80, vmax=90, origin="lower")
    for i in range(5):
        for j in range(5): ax.text(j, i, f1(H[i, j]), ha="center", va="center", color="w", fontsize=5.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(kaps); ax.set_yticks(range(5)); ax.set_yticklabels(taus); ax.set_xlabel("$\\kappa$"); ax.set_ylabel("$\\tau$"); ax.set_title(ttl, fontsize=7)
fig.colorbar(im, ax=axs, shrink=0.8, label="Accuracy (%)")
save(fig, "fig_sensitivity_heatmap", "B4 accuracy at 50\\% mixed noise over the $\\tau\\times\\kappa$ grid (defaults $\\tau{=}0.5,\\kappa{=}0.2$), n=50 seeds per panel.")
# Fig 7 misattribution / skew
d7 = load("results/summary/dev_misattribution_per_seed.csv"); M7 = per_seed(d7, lambda r: (r["condition"], r["method"]))
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True); rates = [0, 0.02, 0.05, 0.1, 0.2, 0.3]
for ax, D in zip(axs, (5, 10, 20)):
    for m, h, lab, c, ls in [("B2_naive", 0, "B2", COL["B2_naive"], "-"), ("B4_rifl_iot", 0, "B4 ($h{=}\\infty$)", COL["B4_hinf"], "-"), ("B4_rifl_iot", 10, "B4 ($h{=}10$)", COL["B4_rifl_iot"], "--")]:
        cn = [f"mis{r}_d{D}_h{h}" for r in rates]; mu = np.array([np.mean(M7[(x, m)]) for x in cn]); ci = np.array([boot_ci(M7[(x, m)]) for x in cn])
        ax.errorbar(rates, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=c, ls=ls, marker="o", ms=2.5, lw=0.9, capsize=1, label=lab)
    ax.set_title(f"delay {D}", fontsize=7); ax.set_xlabel("Misattribution rate / step")
axs[0].set_ylabel("Accuracy (%)"); axs[0].legend(frameon=False)
save(fig, "fig_misattribution", "Accuracy under simulated origin misattribution (probability $\\min(1,\\text{rate}\\cdot\\Delta)$); n=50 development seeds, 95\\% bootstrap CI. At rate$\\cdot\\Delta\\ge1$ every update is mis-credited.")
d7s = load("results/summary/dev_clock_skew_per_seed.csv"); S7 = per_seed(d7s, lambda r: (r["condition"], r["method"]))
fig, ax = plt.subplots(figsize=(W1, 2.4)); modes = ["offset1", "offset-1", "offset2", "offset-2", "offset5", "offset-5", "jitter1", "jitter2", "jitter5", "latency0"]
for k, (m, h, lab, c) in enumerate([("B2_naive", 0, "B2", COL["B2_naive"]), ("B4_rifl_iot", 0, "B4 ($h{=}\\infty$)", COL["B4_hinf"]), ("B4_rifl_iot", 10, "B4 ($h{=}10$)", COL["B4_rifl_iot"])]):
    mu = np.array([np.mean(S7[(f"skew_{x}_d10_h{h}", m)]) for x in modes]); ci = np.array([boot_ci(S7[(f"skew_{x}_d10_h{h}", m)]) for x in modes])
    ax.bar(np.arange(len(modes)) + (k - 1) * 0.27, mu, 0.27, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=c, label=lab, capsize=1, error_kw={"lw": 0.5})
ax.set_xticks(range(len(modes))); ax.set_xticklabels([m.replace("offset", "off ").replace("jitter", "jit ").replace("latency0", "lat.") for m in modes], rotation=60); ax.set_ylim(60, 95); ax.set_ylabel("Accuracy (%)"); ax.legend(frameon=False, ncol=3)
save(fig, "fig_clock_skew", "Accuracy under origin clock skew (constant offset, jitter, latency-based origin without tags) at delay 10; n=50 development seeds, 95\\% bootstrap CI.")
# Fig 8 coupled
e8s = load("results/summary/dev_coupled_per_seed.csv"); E8 = per_seed(e8s, lambda r: (r["condition"], r["method"]), val="mean_r_norm")
fig, ax = plt.subplots(figsize=(W2, 2.4)); cs = ["clean", "noise30", "noise50", "corr30"]
for k, m in enumerate(ms8):
    mu = np.array([np.mean(E8[(c, m)]) for c in cs]); ci = np.array([boot_ci(E8[(c, m)]) for c in cs])
    ax.bar(np.arange(4) + (k - 3) * 0.12, mu, 0.12, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=COL[m], label=LAB[m], capsize=1, error_kw={"lw": 0.5})
ax.set_ylim(0.9, 1.0); ax.set_xticks(range(4)); ax.set_xticklabels(cs); ax.set_ylabel("Mean normalised reward"); ax.legend(frameon=False, ncol=4)
save(fig, "fig_coupled_env", "Coupled (endogenous-state) environment (B4 with $h{=}10$; no $h{=}\\infty$ run exists for this suite): mean normalised reward, n=50 development seeds, 95\\% bootstrap CI, common random numbers across methods.")

# ---------------- gated learners ----------------
pm = {(r["condition"], r["method"]): r for r in T("plus_main")}
ms = ["B0_vanilla", "B0_vote", "B2_naive", "B4_rifl_iot", "B2_plus", "B5_plus", "B4_plus"]
cs = ["clean", "noise30", "noise50", "conflict30", "miss50", "delay20", "corr30", "corr50", "symrep100", "mixedhard_30", "rigfault_30", "independent_both_50", "add_spike_30", "targeted_A_30", "targeted_30", "drift", "drift_noise30"]
lab2 = {"B0_vanilla": "B0", "B0_vote": "B0 vote", "B2_naive": "B2", "B4_rifl_iot": "B4", "B2_plus": "B2+", "B5_plus": "B5+", "B4_plus": "B4+"}
rows = [f"{c.replace('_', ' ')} & " + " & ".join(f"{f1(pm[(c, m)]['acc_mean'])}$\\pm${f1(pm[(c, m)]['acc_sd'])}" for m in ms) + " \\\\" for c in cs]
tex("tab_plus_main", "\\begin{tabular}{l" + "c" * len(ms) + "}\\hline\nCondition & " + " & ".join(lab2[m] for m in ms) + " \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy %, n=50 development seeds; B2/B4 plain at omega 0.99; B*+ add the LLM-anchored gate (omega 0.9)\n")
ab = {(r["variant"], r["condition"], r["method"]): r for r in T("dev_ablation_gated")}; cs2 = ["clean", "noise50", "corr30", "corr50", "drift", "targeted_A_30", "targeted_30"]
rows = [f"{lab} & " + " & ".join(f1(ab[(v, c, m)]["acc_mean"]) for c in cs2) + " \\\\" for lab, v, m in [("plain B4 $\\omega{=}0.5$", "om0.5", "B4_rifl_iot"), ("plain B4 $\\omega{=}0.9$", "om0.9", "B4_rifl_iot"), ("B4+ $\\omega{=}0.5$", "om0.5", "B4_plus"), ("B4+ $\\omega{=}0.9$ (frozen)", "om0.9", "B4_plus"), ("B4+ change detection", "cdon", "B4_plus"), ("B4+ ref. debiasing", "ref_debias", "B4_plus")]]
tex("tab_plus_ablation", "\\begin{tabular}{l" + "c" * len(cs2) + "}\\hline\nVariant & " + " & ".join(c.replace("_", " ") for c in cs2) + " \\\\\\hline\n" + "\n".join(rows) + "\n\\hline\\end{tabular}\n% accuracy %, n=50 development seeds\n")
P2 = per_seed(load("results/summary/dev_gated_per_seed.csv"), lambda r: (r["condition"], r["method"]))
fig, ax = plt.subplots(figsize=(W2, 2.7)); cs3 = ["clean", "noise50", "corr30", "corr50", "symrep100", "targeted_A_30", "targeted_30", "drift"]
for k, m in enumerate(["B0_vanilla", "B0_vote", "B2_plus", "B5_plus", "B4_plus"]):
    mu = np.array([np.mean(P2[(c, m)]) for c in cs3]); ci = np.array([boot_ci(P2[(c, m)]) for c in cs3])
    ax.bar(np.arange(len(cs3)) + (k - 2) * 0.16, mu, 0.16, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=["#7f7f7f", "#bbbbbb", "#0072B2", "#E69F00", "#D55E00"][k], label=lab2[m], capsize=1, error_kw={"lw": 0.5})
ax.set_xticks(range(len(cs3))); ax.set_xticklabels([c.replace("_", " ") for c in cs3], rotation=25); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105); ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.12))
save(fig, "fig_plus_robustness", "Gated learners (B2+, B5+, B4+) against the unlearned LLM (B0), the vote-only control (B0 vote) and an action-aware adversary (targeted\\_A: channel A only; targeted: both channels); n=50 development seeds, 95\\% bootstrap CI.")
# captions + macros
with open("results/figures/captions.tex", "w") as f:
    for k, v in CAP.items(): f.write(f"\\newcommand{{\\cap{k.replace('_', '')}}}{{{v}}}\n")
with open("results/latex/results_macros.tex", "w") as f:
    f.write("% generated by make_dev_figures.py from results/summary/results_store.json\n\\makeatletter\n\\newcommand{\\res}[1]{\\@nameuse{res@#1}}\n")
    for k, v in sorted(store.items()): f.write(f"\\@namedef{{res@{k}}}{{{v}}}\n")
    f.write("\\makeatother\n")
print("tables:", len(glob.glob("results/latex/*.tex")), "figures:", len(glob.glob("results/figures/*.pdf")))
