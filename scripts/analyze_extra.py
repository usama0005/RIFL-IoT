"""Post-test evaluations of the frozen method test seeds 200-249.
  sev  severity sweeps + fault types (test_severity[_esc])        -> test_sev.csv, tab/fig test_severity
  cpl  coupled environment (test_coupled[_esc])                  -> test_cpl.csv, tab/fig test_coupled
  i5   other LLMs (test_llm_<model>[_escape], test_building_qwen1p5b[_ref]); 7B reference = test_* -> test_llms*.csv, tab test_llms
usage: analyze_extra.py [sev] [cpl] [i5]   (default: all whose runs exist). Same statistics as analyze_main.py."""
import csv, glob, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from statlib import r1, boot_ci, paired, add_holm, summary_files

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
W2 = 7.16
TAB, TEX, FIG = "results/tables", "results/latex", "results/figures"
LAB = {"B0_vanilla": "LLM", "B0_vote": "Vote", "B2_naive": "B2", "B5_blind_mask": "B5", "B4_rifl_iot": "B4 ($h{=}\\infty$)", "B4_plus": "B4+",
       "B2_plus_esc": "B2+esc", "B4_plus_esc": "B4+esc", "E5_ucb_delay": "UCB-delay", "E5_ucb_rho": "UCB+$\\rho$", "E5_swucb": "SW-UCB"}
COL = {"B0_vanilla": "#7f7f7f", "B0_vote": "#bbbbbb", "B2_naive": "#56B4E9", "B4_rifl_iot": "#8B1A1A", "B4_plus": "#E69F00", "B2_plus_esc": "#0072B2",
       "B4_plus_esc": "#D55E00", "E5_ucb_delay": "#999933", "E5_ucb_rho": "#009E73", "E5_swucb": "#CC79A7", "B5_blind_mask": "#F0E442"}
OUT = []
want = set(sys.argv[1:]) or {"sev", "cpl", "llms"}


def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None


def load(eid, suffix="", D=None):
    D = D if D is not None else defaultdict(dict)
    for f in summary_files(eid):
        for r in csv.DictReader(open(f)):
            D[(r["method"] + suffix, r["condition"])].setdefault(int(r["seed"]), {k: num(v) for k, v in r.items()})
    return D


def exists(eid): return bool(summary_files(eid))


def wcsv(name, rows):
    p = f"{TAB}/test_{name}.csv"; keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    OUT.append(p)


def wtex(name, s): p = f"{TEX}/tab_test_{name}.tex"; open(p, "w").write(s); OUT.append(p)


def save(fig, name):
    p = f"{FIG}/fig_test_{name}.pdf"; fig.savefig(p, bbox_inches="tight"); fig.savefig(p.replace(".pdf", ".png"), dpi=130, bbox_inches="tight")
    plt.close(fig); OUT.append(p)


def f1(x): return f"{r1(x):.1f}"
def stars(p): return "$^{\\ast\\ast}$" if p < 0.01 else ("$^{\\ast}$" if p < 0.05 else "")


def means(D, key, scale):
    rows = []
    for (m, c), v in sorted(D.items()):
        x = [scale * y[key] for y in v.values() if y.get(key) is not None]
        rows.append({"method": m, "condition": c, "n": len(x), "mean": float(np.mean(x)), "sd": float(np.std(x, ddof=1)) if len(x) > 1 else 0.0})
    return rows


def contrasts(D, a, bs, conds, key, scale, fam=""):
    rows = []
    for b in bs:
        for c in conds:
            if (a, c) not in D or (b, c) not in D: continue
            s = sorted(set(D[(a, c)]) & set(D[(b, c)]))
            st = paired([scale * D[(a, c)][x][key] for x in s], [scale * D[(b, c)][x][key] for x in s])
            rows.append({"family": f"{fam}{a}-{b}", "a": a, "b": b, "condition": c, "n": st["n"], "diff": st["mean_diff"], "wins": st["wins"],
                         "ties": st["ties"], "losses": st["losses"], "p_wilcoxon": st["p_wilcoxon"]})
    return add_holm(rows, lambda r: r["family"])


# --------------------------------------------------------------- severity sweeps and fault types
if "sev" in want and exists("test_severity"):
    D = load("test_severity"); load("test_severity_escape", "_esc", D)
    M = {(r["condition"], r["method"]): r for r in means(D, "accuracy", 100)}; wcsv("sev", list(M.values()))
    conds = sorted({c for _, c in D}, key=lambda c: (c.startswith("sweep"), c))
    ms = ["B0_vote", "B2_naive", "B4_rifl_iot", "B4_plus", "B2_plus_esc", "B4_plus_esc"]
    CR = contrasts(D, "B4_plus_esc", ["B4_plus", "B4_rifl_iot"], conds, "accuracy", 100); wcsv("sev_contrasts", CR)
    C = {(r["b"], r["condition"]): r for r in CR}
    lines = [c.replace("_", " ") + " & " + " & ".join(f1(M[(c, m)]["mean"]) if (c, m) in M else "--" for m in ms) + " & " +
             " & ".join(f"{r1(C[(b, c)]['diff']):+.1f}{stars(C[(b, c)]['p_wilcoxon_holm'])}" if (b, c) in C else "--" for b in ["B4_plus", "B4_rifl_iot"]) + " \\\\" for c in conds]
    wtex("sev", "\\begin{tabular}{l" + "c" * (len(ms) + 2) + "}\\hline\nCondition & " + " & ".join(LAB[m] for m in ms) + " & esc$-$B4+ & esc$-$B4 \\\\\\hline\n" +
         "\n".join(lines) + "\n\\hline\\end{tabular}\n% accuracy %, test seeds 200-249, frozen configuration (B4 plain: h=inf, omega 0.99). Last two columns: B4+esc minus"
         " comparator, paired, * p<0.05 ** p<0.01 Wilcoxon, Holm over conditions\n")
    P = {k: [100 * x["accuracy"] for x in v.values()] for k, v in D.items()}
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.3), sharey=True)
    for ax, (kind, vals, xl) in zip(axs, [("add_spike", [0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5], "Additive spike magnitude"),
                                          ("stuck_jitter", [0, 0.005, 0.01, 0.02, 0.05], "Stuck-sensor jitter $\\sigma$"), ("shift", [0.1, 0.2, 0.3, 0.5], "In-range shift magnitude")]):
        cn = [f"sweep_{kind}_{v}" for v in vals]
        for m in ["B2_naive", "B4_rifl_iot", "B4_plus", "B4_plus_esc"]:
            if not all((m, c) in P for c in cn): continue
            mu = np.array([np.mean(P[(m, c)]) for c in cn]); ci = np.array([boot_ci(P[(m, c)]) for c in cn])
            ax.errorbar(vals, mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=COL[m], marker="o", ms=2.5, lw=0.9, capsize=1, label=LAB[m])
        ax.set_xlabel(xl)
    axs[0].set_ylabel("Accuracy (%)"); axs[0].legend(frameon=False, fontsize=5); save(fig, "severity_sweeps")

# --------------------------------------------------------------- coupled environment
if "cpl" in want and exists("test_coupled"):
    D = load("test_coupled"); load("test_coupled_escape", "_esc", D)
    M = {(r["condition"], r["method"]): r for r in means(D, "mean_r_norm", 1)}; wcsv("cpl", list(M.values()))
    conds = ["clean", "noise30", "noise50", "corr30"]
    ms = [m for m in ["B0_vanilla", "B0_vote", "B2_naive", "B4_rifl_iot", "B4_plus", "B2_plus_esc", "B4_plus_esc", "E5_ucb_delay", "E5_ucb_rho", "E5_swucb"] if ("clean", m) in M]
    CR = contrasts(D, "B4_plus_esc", ["B0_vanilla", "B4_plus", "B4_rifl_iot", "E5_ucb_rho"], conds, "mean_r_norm", 1); wcsv("cpl_contrasts", CR)
    wtex("cpl", "\\begin{tabular}{l" + "c" * len(conds) + "}\\hline\nMethod & " + " & ".join(conds) + " \\\\\\hline\n" +
         "\n".join(LAB[m] + " & " + " & ".join(f"{M[(c, m)]['mean']:.3f}" for c in conds) + " \\\\" for m in ms) +
         "\n\\hline\\end{tabular}\n% coupled (endogenous-state) environment, mean normalised reward, test seeds 200-249, frozen configuration\n")
    P = {k: [x["mean_r_norm"] for x in v.values()] for k, v in D.items()}
    fig, ax = plt.subplots(figsize=(W2, 2.4)); wd = 0.8 / len(ms)
    for k, m in enumerate(ms):
        mu = np.array([np.mean(P[(m, c)]) for c in conds]); ci = np.array([boot_ci(P[(m, c)]) for c in conds])
        ax.bar(np.arange(4) + (k - (len(ms) - 1) / 2) * wd, mu, wd, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=COL.get(m), label=LAB[m], capsize=1, error_kw={"lw": 0.5})
    lo = min(min(np.mean(P[(m, c)]) for c in conds) for m in ms)
    ax.set_ylim(max(0, np.floor(lo * 20) / 20 - 0.05), 1.0); ax.set_xticks(range(4)); ax.set_xticklabels(conds); ax.set_ylabel("Mean normalised reward")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.2)); save(fig, "coupled_env")

# --------------------------------------------------------------- other LLMs
if "llms" in want:
    MOD = [("7B", "Qwen2.5-7B (AWQ)", "test_hydraulic", "test_hydraulic_escape"), ("q3", "Qwen2.5-3B", "test_llm_qwen3b", "test_llm_qwen3b_escape"),
           ("q15", "Qwen2.5-1.5B", "test_llm_qwen1p5b", "test_llm_qwen1p5b_escape"), ("l8", "Llama-3.1-8B (FP8)", "test_llm_llama8b", "test_llm_llama8b_escape")]
    conds = ["clean", "noise30", "noise50", "corr30", "miss50", "delay20", "drift", "mixedhard_30", "targeted_A_30", "p40_clean", "p100_clean"]
    rows, crs = [], []
    for key, name, h, e in MOD:
        if not exists(h): continue
        D = load(h); load(e, "_esc", D)
        for (m, c), v in D.items():
            if c not in conds or m not in ("B0_vanilla", "B0_vote", "B4_plus", "B2_plus_esc", "B4_plus_esc"): continue
            acc = [100 * x["accuracy"] for x in v.values()]
            rows.append({"model": name, "method": m, "condition": c, "n": len(acc), "acc_mean": float(np.mean(acc)),
                         "parse_fail": float(np.mean([x.get("parse_fail_rate") or 0 for x in v.values()])),
                         "perception_acc": float(np.mean([x.get("perception_acc") or 0 for x in v.values()]))})
        for r in contrasts(D, "B4_plus_esc", ["B0_vanilla", "B0_vote", "B4_plus"], conds, "accuracy", 100, fam=name + ":"):
            r["model"] = name; crs.append(r)
    if rows:
        wcsv("llms", rows); wcsv("llms_contrasts", crs)
        R = {(r["model"], r["method"], r["condition"]): r for r in rows}; C = {(r["model"], r["b"], r["condition"]): r for r in crs}
        models = [n for _, n, h, _ in MOD if exists(h)]
        lines = []
        for mo in models:
            pf = np.mean([r["parse_fail"] for r in rows if r["model"] == mo and r["method"] == "B0_vanilla"])
            for c in ["clean", "noise50", "corr30", "drift", "p40_clean", "p100_clean"]:
                cells = [f1(R[(mo, m, c)]["acc_mean"]) if (mo, m, c) in R else "--" for m in ["B0_vanilla", "B0_vote", "B4_plus", "B4_plus_esc"]]
                d = [f"{r1(C[(mo, b, c)]['diff']):+.1f}{stars(C[(mo, b, c)]['p_wilcoxon_holm'])}" if (mo, b, c) in C else "--" for b in ["B0_vanilla", "B0_vote"]]
                lines.append(f"{mo if c == 'clean' else ''} & {c.replace('_', ' ')} & " + " & ".join(cells + d) + (f" & {100 * pf:.1f}" if c == "clean" else " & ") + " \\\\")
            lines.append("\\hline")
        wtex("llms", "\\begin{tabular}{llcccccccc}\\hline\nLLM & Condition & LLM & Vote & B4+ & B4+esc & esc$-$LLM & esc$-$Vote & parse fail (\\%) \\\\\\hline\n" +
             "\n".join(lines) + "\n\\end{tabular}\n% accuracy %, test seeds 200-249, frozen method, only the LLM changes; paired Wilcoxon, Holm over conditions per model and contrast\n")
    # building with the 1.5B model
    if exists("test_building_qwen1p5b"):
        Bd = load("test_building_qwen1p5b"); load("test_building_qwen1p5b_ref", "", Bd); B7 = load("test_building"); load("test_building_ref", "", B7)
        out = []
        for name, D in [("Qwen2.5-7B (AWQ)", B7), ("Qwen2.5-1.5B", Bd)]:
            for (m, c), v in sorted(D.items()):
                if m not in ("B0_vanilla", "B0_vote", "B4_plus") or c.startswith("corr"): continue
                out.append({"model": name, "method": m, "condition": c, "n": len(v), "reward": float(np.mean([x["mean_reward"] for x in v.values()])),
                            "viol": float(np.mean([100 * x["violation_rate"] for x in v.values()])), "kWh": float(np.mean([x["energy_kwh"] for x in v.values()]))})
            for c in ["clean", "noise50"]:
                Dx = dict(D); Dx[("esc", c)] = D[("B4_plus", c + "__esc")]; Dx[("LLM", c)] = D[("B0_vanilla", "clean")]
                for r in contrasts(Dx, "esc", ["LLM"], [c], "mean_reward", 1, fam=name + ":"): r["model"] = name; crs.append(r)
        wcsv("llms_building", out)
        bl = [f"{r['model']} & {LAB.get(r['method'], r['method'])} & {r['condition'].replace('__esc', ' esc')} & {r['reward']:.3f} & {f1(r['viol'])} & {r['kWh']:.0f} \\\\" for r in out]
        wtex("llms_building", "\\begin{tabular}{lllccc}\\hline\nLLM & Method & Feedback & Reward & Viol. (\\%) & kWh \\\\\\hline\n" + "\n".join(bl) +
             "\n\\hline\\end{tabular}\n% building test, seeds 200-249, frozen method, only the LLM changes\n")
        wcsv("llms_contrasts", crs)

print("\n".join(OUT))
