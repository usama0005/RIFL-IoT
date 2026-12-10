"""Paired contrasts and two figures from the test-seed summaries (no new runs).

Contrasts not covered by analyze_main.py: B4+ against B2+, B5+, the raw LLM and the vote; plain B4 against B2 and B5;
learned rho (RIFL_learn) against B4+; UCB+rho against UCB1. Each (contrast, metric) is one Holm family over the 43
hydraulic test conditions, the same rule as analyze_main.py.
Figures: fig_test_robustness (gated learners across feedback imperfections) and fig_test_llms (LLM_ROWS).
usage: python scripts/analyze_contrasts.py"""
import csv, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from statlib import r1, boot_ci, paired, add_holm, summary_files

TAB, FIG = "results/tables", "results/figures"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})


def load(eid, suffix=""):
    import glob
    D = defaultdict(dict)
    for f in summary_files(eid):
        for r in csv.DictReader(open(f)):
            D[(r["method"] + suffix, r["condition"])].setdefault(int(r["seed"]), float(r["accuracy"]) * 100)
    return D


H = load("test_hydraulic"); H.update(load("test_hydraulic_escape", "_esc"))
conds = sorted({c for _, c in H})
pairs = [("B4_plus", "B2_plus"), ("B4_plus", "B5_plus"), ("B4_plus", "B0_vanilla"), ("B4_plus", "B0_vote"),
         ("B4_rifl_iot", "B2_naive"), ("B4_rifl_iot", "B5_blind_mask"), ("RIFL_learn", "B4_plus"), ("E5_ucb_rho", "E5_ucb1"),
         ("B4_plus_esc", "B5_plus_esc")]
rows = []
for a, b in pairs:
    for c in conds:
        if (a, c) not in H or (b, c) not in H: continue
        s = sorted(set(H[(a, c)]) & set(H[(b, c)]))
        st = paired([H[(a, c)][x] for x in s], [H[(b, c)][x] for x in s])
        rows.append({"family": f"{a} - {b}", "a": a, "b": b, "condition": c, "n": st["n"],
                     "mean_a": float(np.mean([H[(a, c)][x] for x in s])), "mean_b": float(np.mean([H[(b, c)][x] for x in s])),
                     "diff": st["mean_diff"], "ci_lo": st["ci_lo"], "ci_hi": st["ci_hi"], "dz": st["dz"],
                     "wins": st["wins"], "ties": st["ties"], "losses": st["losses"], "p_wilcoxon": st["p_wilcoxon"]})
add_holm(rows, lambda r: r["family"])
p = f"{TAB}/test_paper_contrasts.csv"
with open(p, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("wrote", p)
KEY = ["clean", "noise30", "noise50", "conflict30", "mixedhard_50", "rigfault_50", "inrange_shift_30", "jitter_stuck_30",
       "independent_both_50", "targeted_A_30", "corr30", "symrep100", "miss50", "delay20", "drift"]
for r in rows:
    if r["condition"] in KEY:
        print(f'{r["family"]:28s} {r["condition"]:20s} {r1(r["mean_a"]):5.1f} {r1(r["mean_b"]):5.1f} {r1(r["diff"]):+5.1f} '
              f'[{r1(r["ci_lo"]):+.1f},{r1(r["ci_hi"]):+.1f}] {r["wins"]}/{r["ties"]}/{r["losses"]} holm={r["p_wilcoxon_holm"]:.2g}')


# ---------------------------------------------------------------- figure: robustness of the gated learners
def ci(m, c):
    v = list(H[(m, c)].values()); lo, hi = boot_ci(v); mu = float(np.mean(v)); return mu, mu - lo, hi - mu


FC = [("clean", "clean"), ("noise30", "noise\n30%"), ("noise50", "noise\n50%"), ("conflict30", "conflict\n30%"), ("miss50", "missing\n50%"),
      ("delay20", "delay\n20"), ("mixedhard_50", "mixed-hard\n50%"), ("rigfault_50", "rig fault\n50%"), ("jitter_stuck_30", "jittered\nstuck 30%"),
      ("targeted_A_30", "adversary\nch. A 30%")]
MS = [("B0_vanilla", "LLM", "#7f7f7f"), ("B0_vote", "Vote", "#bbbbbb"), ("B2_plus", "B2+", "#56B4E9"), ("B5_plus", "B5+", "#009E73"),
      ("B4_plus", "B4+", "#E69F00"), ("B4_plus_esc", "B4+esc", "#D55E00")]
fig, ax = plt.subplots(figsize=(7.16, 2.1))
x = np.arange(len(FC)); wdt = 0.8 / len(MS)
for i, (m, lab, col) in enumerate(MS):
    vals = [ci(m, c) for c, _ in FC]
    ax.bar(x + (i - (len(MS) - 1) / 2) * wdt, [v[0] for v in vals], wdt, color=col, label=lab,
           yerr=np.array([[v[1] for v in vals], [v[2] for v in vals]]), error_kw=dict(lw=0.6, capsize=1.2))
ax.set_xticks(x); ax.set_xticklabels([l for _, l in FC]); ax.set_ylim(50, 100); ax.set_ylabel("Accuracy (%)")
ax.legend(ncol=len(MS), loc="upper center", bbox_to_anchor=(0.5, 1.17), frameon=False)
fig.savefig(f"{FIG}/fig_test_robustness.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/fig_test_robustness.png", dpi=130, bbox_inches="tight")
plt.close(fig); print("wrote fig_test_robustness")

# ---------------------------------------------------------------- figure: other LLMs (clean feedback and wholly wrong prior)
LLM_ROWS = {}
for r in csv.DictReader(open(f"{TAB}/test_llms.csv")):
    LLM_ROWS[(r.get("llm") or r.get("model"), r["condition"], r["method"])] = float(r["acc_mean"])
models = list(dict.fromkeys(k[0] for k in LLM_ROWS))
print("models:", models)
MOD = [("Qwen2.5\n7B", "test_hydraulic", "test_hydraulic_escape"), ("Llama-3.1\n8B", "test_llm_llama8b", "test_llm_llama8b_escape"),
       ("Qwen2.5\n3B", "test_llm_qwen3b", "test_llm_qwen3b_escape"), ("Qwen2.5\n1.5B", "test_llm_qwen1p5b", "test_llm_qwen1p5b_escape")]
MI = [("B0_vanilla", "LLM", "#7f7f7f"), ("B0_vote", "Vote", "#bbbbbb"), ("B4_plus", "B4+", "#E69F00"), ("B4_plus_esc", "B4+esc", "#D55E00")]
fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.0), sharey=True)
for ax, cond, title in [(axs[0], "clean", "Clean feedback"), (axs[1], "p100_clean", "Injected wholly wrong prior, clean feedback")]:
    x = np.arange(len(MOD)); wdt = 0.8 / len(MI)
    mi = MI if cond == "clean" else MI[1:]          # the injection changes the vote and the prior only, not the raw LLM
    wdt = 0.8 / len(mi)
    for i, (m, lab, col) in enumerate(mi):
        mu, lo, hi = [], [], []
        for name, e, ee in MOD:
            D = load(e); D.update(load(ee, "_esc")); v = list(D[(m, cond)].values()); a, b = boot_ci(v)
            mu.append(np.mean(v)); lo.append(np.mean(v) - a); hi.append(b - np.mean(v))
        ax.bar(x + (i - (len(mi) - 1) / 2) * wdt, mu, wdt, color=col, label=lab, yerr=np.array([lo, hi]), error_kw=dict(lw=0.6, capsize=1.2))
    ax.set_xticks(x); ax.set_xticklabels([n for n, _, _ in MOD]); ax.set_title(title, fontsize=7); ax.set_ylim(0, 100)
axs[0].set_ylabel("Accuracy (%)")
axs[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(1.05, 1.27), frameon=False)
fig.savefig(f"{FIG}/fig_test_llms.pdf", bbox_inches="tight"); fig.savefig(f"{FIG}/fig_test_llms.png", dpi=130, bbox_inches="tight")
plt.close(fig); print("wrote fig_test_llms")
