"""Main tables and figures (vote gain, main table, baseline rows, building), from per-seed summaries only.
Fixed before the test run (FINAL_CONFIGURATION_FROZEN); validated on validation-seed runs of the same configs.

usage: analyze_main.py TAG --hyd EID --esc EID --bld EID --bldref EID [--no-det]
  TAG   'val' or 'test' (prefix of every output; the test run writes test_*)
  --hyd main hydraulic suite (all methods, no escape)   --esc plus learners with escape (renamed <method>_esc)
  --bld building learners (conditions c and c__esc)      --bldref building raw LLM / vote (feedback-free)
Outputs: results/tables/<TAG>_*.csv, results/latex/tab_<TAG>_*.tex, results/figures/fig_<TAG>_*.pdf.
Statistics: paired Wilcoxon over seeds (over seed x context strata), Holm within each (contrast, metric) family
across conditions, W/T/L counts, one rounding rule (statlib.r1)."""
import argparse, csv, glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, "scripts")
from statlib import r1, boot_ci, paired, add_holm, summary_files

ap = argparse.ArgumentParser()
ap.add_argument("tag"); ap.add_argument("--hyd"); ap.add_argument("--esc"); ap.add_argument("--bld"); ap.add_argument("--bldref")
ap.add_argument("--no-det", action="store_true")
A = ap.parse_args()
TAB, TEX, FIG = "results/tables", "results/latex", "results/figures"
for d in (TAB, TEX, FIG): os.makedirs(d, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"], "font.size": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": 0.6, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
W1, W2 = 3.5, 7.16
SEEDS_LABEL = {"val": "validation seeds 100-149", "test": "test seeds 200-249"}.get(A.tag, A.tag)
LAB = {"B0_vanilla": "LLM", "B0_vote": "Vote", "B2_naive": "B2", "B5_blind_mask": "B5", "B4_rifl_iot": "B4", "B2_plus": "B2+",
       "B5_plus": "B5+", "B4_plus": "B4+", "B2_plus_esc": "B2+esc", "B5_plus_esc": "B5+esc", "B4_plus_esc": "B4+esc",
       "RIFL_learn": "B4+learned", "E5_ucb1": "UCB1", "E5_ucb_delay": "UCB-delay", "E5_swucb": "SW-UCB", "E5_ucb_rho": "UCB+$\\rho$",
       "E5_ts_rho": "TS+$\\rho$", "E5_exp3p": "Exp3.P", "E5_barbar": "BARBAR", "E5_mlaae": "ML-AAE", "E5_median_ucb": "Median-UCB"}
COL = {"B0_vanilla": "#7f7f7f", "B0_vote": "#bbbbbb", "B2_plus": "#56B4E9", "B4_plus": "#E69F00", "B2_plus_esc": "#0072B2", "B4_plus_esc": "#D55E00"}
PRIMARY = "B4_plus_esc"
OUT = []                                   # files written, printed at the end


def num(v):
    try: return float(v)
    except (TypeError, ValueError): return None


def load(eid, suffix=""):
    """{(method, condition): {seed: row}}; later files never overwrite a seed already read (dedupe)."""
    D = defaultdict(dict)
    files = summary_files(eid)
    for f in files:
        for r in csv.DictReader(open(f)):
            D[(r["method"] + suffix, r["condition"])].setdefault(int(r["seed"]), {k: num(v) for k, v in r.items()})
    if not D: sys.exit(f"no summaries for {eid}")
    return D


def wcsv(name, rows):
    p = f"{TAB}/{A.tag}_{name}.csv"
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    OUT.append(p)


def wtex(name, s):
    p = f"{TEX}/tab_{A.tag}_{name}.tex"; open(p, "w").write(s); OUT.append(p)


def save(fig, name):
    p = f"{FIG}/fig_{A.tag}_{name}.pdf"; fig.savefig(p, bbox_inches="tight")
    fig.savefig(p.replace(".pdf", ".png"), dpi=130, bbox_inches="tight"); plt.close(fig); OUT.append(p)   # png: quick preview


def f1(x): return f"{r1(x):.1f}"


def stars(p): return "$^{\\ast\\ast}$" if p < 0.01 else ("$^{\\ast}$" if p < 0.05 else "")


def contrast_rows(D, pairs, conds, metrics):
    """pairs: [(a, b)]; each (a, b, metric) is one Holm family over conditions. Rows carry mean diff (a - b) and W/T/L."""
    rows = []
    for a, b in pairs:
        for key, scale, name in metrics:
            for c in conds:
                ka, kb = (a, c), (b if isinstance(b, tuple) else (b, c))
                if ka not in D or kb not in D: continue
                s = sorted(set(D[ka]) & set(D[kb]))
                if len(s) < 2: continue
                st = paired([scale * D[ka][x][key] for x in s], [scale * D[kb][x][key] for x in s])
                rows.append({"family": f"{a} - {b if isinstance(b, str) else b[0]} | {name}", "a": a, "b": b if isinstance(b, str) else "/".join(b),
                             "condition": c, "metric": name, "n": st["n"], "mean_a": float(np.mean([scale * D[ka][x][key] for x in s])),
                             "mean_b": float(np.mean([scale * D[kb][x][key] for x in s])), "diff": st["mean_diff"], "ci_lo": st["ci_lo"],
                             "ci_hi": st["ci_hi"], "wins": st["wins"], "ties": st["ties"], "losses": st["losses"], "p_wilcoxon": st["p_wilcoxon"]})
    return add_holm(rows, lambda r: r["family"])


# ====================================================================== hydraulic
if A.hyd:
    H = load(A.hyd)
    if A.esc: H.update(load(A.esc, "_esc"))
    conds = sorted({c for _, c in H}, key=lambda c: (c.startswith("p"), c))
    methods = sorted({m for m, _ in H})
    print(f"hydraulic: {len(methods)} methods x {len(conds)} conditions;", "seeds per cell:", sorted({len(v) for v in H.values()}))
    # ---- main table: every condition, every method (mean, sd, n)
    rows = []
    for c in conds:
        for m in methods:
            v = H.get((m, c))
            if not v: continue
            acc = [100 * x["accuracy"] for x in v.values()]; reg = [x["exp_regret"] for x in v.values()]
            rows.append({"condition": c, "method": m, "n": len(acc), "acc_mean": float(np.mean(acc)), "acc_sd": float(np.std(acc, ddof=1)) if len(acc) > 1 else 0.0,
                         "regret_mean": float(np.mean(reg)), "acc_lt_70": int(sum(a < 70 for a in acc))})
    wcsv("hyd_main", rows)
    M = {(r["condition"], r["method"]): r for r in rows}
    show = [m for m in ["B0_vanilla", "B0_vote", "B4_rifl_iot", "B2_plus", "B4_plus", "B2_plus_esc", "B4_plus_esc"] if any((c, m) in M for c in conds)]
    lines = []
    for c in conds:
        cells = [M[(c, m)]["acc_mean"] if (c, m) in M else None for m in show]; best = max(x for x in cells if x is not None)
        lines.append(c.replace("_", " ") + " & " + " & ".join("--" if x is None else (f"\\textbf{{{f1(x)}}}" if x == best else f1(x)) for x in cells) + " \\\\")
    n = M[(conds[0], show[0])]["n"]
    wtex("hyd_main", "\\begin{tabular}{l" + "c" * len(show) + "}\\hline\nCondition & " + " & ".join(LAB[m] for m in show) + " \\\\\\hline\n" +
         "\n".join(lines) + f"\n\\hline\\end{{tabular}}\n% accuracy %, mean over n={n} {SEEDS_LABEL}; bold = best of the shown methods\n")
    # ---- primary contrasts (accuracy and regret)
    pairs = [(PRIMARY, b) for b in ["B0_vanilla", "B0_vote", "B4_plus", "B2_plus_esc"] if any((b, c) in H for c in conds)]
    CR = contrast_rows(H, pairs, conds, [("accuracy", 100, "acc"), ("exp_regret", 1, "regret")])
    wcsv("hyd_contrasts", CR)
    C = {(r["b"], r["condition"], r["metric"]): r for r in CR}
    lines = []
    for c in conds:
        cell = []
        for _, b in pairs:
            r = C.get((b, c, "acc"))
            cell.append("--" if r is None else f"{r1(r['diff']):+.1f}{stars(r['p_wilcoxon_holm'])} ({r['wins']}/{r['ties']}/{r['losses']})")
        lines.append(c.replace("_", " ") + " & " + " & ".join(cell) + " \\\\")
    wtex("hyd_contrasts", "\\begin{tabular}{l" + "c" * len(pairs) + "}\\hline\nCondition & " + " & ".join(f"vs {LAB[b]}" for _, b in pairs) +
         " \\\\\\hline\n" + "\n".join(lines) + f"\n\\hline\\end{{tabular}}\n% {LAB[PRIMARY]} minus comparator, accuracy points, paired over {SEEDS_LABEL};"
         " W/T/L in brackets; * p<0.05, ** p<0.01 Wilcoxon, Holm over conditions per column\n")
    # ---- baseline rows (all bandit baselines next to the primary method)
    base = [m for m in methods if m.startswith("E5_")]
    if base:
        bc = [c for c in ["clean", "noise30", "noise50", "corr30", "corr50", "miss50", "delay10", "delay20", "drift", "drift_noise30",
                          "mixedhard_30", "targeted_A_30", "p40_clean", "p100_clean", "p100_noise50"] if (c, PRIMARY) in M or (c, base[0]) in M]
        bm = ["B0_vanilla", "B0_vote"] + base + [PRIMARY]
        wcsv("baselines", [M[(c, m)] for c in bc for m in bm if (c, m) in M])
        lines = [LAB.get(m, m) + " & " + " & ".join(f1(M[(c, m)]["acc_mean"]) if (c, m) in M else "--" for c in bc) + " \\\\" for m in bm]
        wtex("baselines", "\\begin{tabular}{l" + "c" * len(bc) + "}\\hline\nMethod & " + " & ".join(c.replace("_", " ") for c in bc) +
             " \\\\\\hline\n" + "\n".join(lines) + f"\n\\hline\\end{{tabular}}\n% accuracy %, n={n} {SEEDS_LABEL}; bandit hyperparameters frozen in E5_FROZEN_HP"
             " (Median-UCB: c 0.1, window 50, fixed a priori)\n")
        bcr = contrast_rows(H, [(PRIMARY, m) for m in base], bc, [("accuracy", 100, "acc")]); wcsv("baselines_contrasts", bcr)
    # ---- learned vs vote-only, all seeds and the wrong-prior strata (defined from the vote run only)
    VOTE_ROWS = []
    learners = [m for m in ["B2_plus", "B4_plus", "B2_plus_esc", "B4_plus_esc", "RIFL_learn"] if any((m, c) in H for c in conds)]
    for c in conds:
        vote = H.get(("B0_vote", c))
        if not vote: continue
        for m in learners:
            v = H.get((m, c))
            if not v: continue
            s = sorted(set(v) & set(vote)); st = paired([100 * v[x]["accuracy"] for x in s], [100 * vote[x]["accuracy"] for x in s])
            # strata: (seed, context) where the vote-only run is wrong on most visits of that context
            la, lv = [], []
            for x in s:
                for ctx in ("healthy", "degraded", "critical"):
                    a, b = v[x].get(f"acc_{ctx}"), vote[x].get(f"acc_{ctx}")
                    if a is not None and b is not None and b < 0.5: la.append(100 * a); lv.append(100 * b)
            sw = paired(la, lv) if len(la) >= 5 else None
            VOTE_ROWS.append({"condition": c, "method": m, "n_seeds": st["n"], "acc_learner": float(np.mean([100 * v[x]["accuracy"] for x in s])),
                       "acc_vote": float(np.mean([100 * vote[x]["accuracy"] for x in s])), "diff": st["mean_diff"], "wins": st["wins"], "ties": st["ties"],
                       "losses": st["losses"], "p_wilcoxon": st["p_wilcoxon"], "n_wrong_strata": len(la),
                       "wrong_acc_learner": float(np.mean(la)) if la else None, "wrong_acc_vote": float(np.mean(lv)) if lv else None,
                       "wrong_diff": sw["mean_diff"] if sw else None, "wrong_wtl": f"{sw['wins']}/{sw['ties']}/{sw['losses']}" if sw else None,
                       "p_wrong": sw["p_wilcoxon"] if sw else 1.0})
    add_holm(VOTE_ROWS, lambda r: ("all", r["method"])); add_holm(VOTE_ROWS, lambda r: ("wrong", r["method"]), pkey="p_wrong")
    wcsv("vote_gain", VOTE_ROWS)
    I = {(r["condition"], r["method"]): r for r in VOTE_ROWS}
    sh = [m for m in ["B4_plus", "B4_plus_esc", "B2_plus_esc"] if m in learners]
    lines = []
    for c in conds:
        if (c, sh[0]) not in I: continue
        cell = []
        for m in sh:
            r = I[(c, m)]
            w = "--" if r["wrong_diff"] is None else f"{r1(r['wrong_diff']):+.1f}{stars(r['p_wrong_holm'])} [{r['n_wrong_strata']}]"
            cell += [f"{r1(r['diff']):+.1f}{stars(r['p_wilcoxon_holm'])}", w]
        lines.append(f"{c.replace('_', ' ')} & {f1(I[(c, sh[0])]['acc_vote'])} & " + " & ".join(cell) + " \\\\")
    wtex("vote_gain", "\\begin{tabular}{lc" + "cc" * len(sh) + "}\\hline\n & Vote & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{{LAB[m]} $-$ Vote}}" for m in sh) +
         " \\\\\nCondition & acc. & " + " & ".join("all & wrong prior" for _ in sh) + " \\\\\\hline\n" + "\n".join(lines) +
         f"\n\\hline\\end{{tabular}}\n% accuracy points, paired over {SEEDS_LABEL}. 'wrong prior': (seed, context) strata where the vote-only run is"
         " correct on fewer than half the visits (defined from the vote run alone), paired over strata, count in brackets."
         " * p<0.05, ** p<0.01, Wilcoxon, Holm over conditions per method\n")
    # ---- figures: main conditions, and prior-wrongness
    fc = [c for c in ["clean", "noise50", "corr30", "corr50", "symrep100", "miss50", "delay20", "drift", "targeted_A_30", "targeted_30"] if (c, PRIMARY) in M]
    fm = [m for m in ["B0_vanilla", "B0_vote", "B4_plus", "B2_plus_esc", "B4_plus_esc"] if (fc[0], m) in M] if fc else []
    if fc:
        P = {k: [100 * x["accuracy"] for x in v.values()] for k, v in H.items()}
        fig, ax = plt.subplots(figsize=(W2, 2.6)); wd = 0.8 / len(fm)
        for k, m in enumerate(fm):
            mu = np.array([np.mean(P[(m, c)]) for c in fc]); ci = np.array([boot_ci(P[(m, c)]) for c in fc])
            ax.bar(np.arange(len(fc)) + (k - (len(fm) - 1) / 2) * wd, mu, wd, yerr=[mu - ci[:, 0], ci[:, 1] - mu], color=COL.get(m), label=LAB[m], capsize=1, error_kw={"lw": 0.5})
        ax.set_xticks(range(len(fc))); ax.set_xticklabels([c.replace("_", " ") for c in fc], rotation=25); ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 105)
        ax.legend(frameon=False, ncol=len(fm), loc="upper center", bbox_to_anchor=(0.5, 1.13)); save(fig, "hyd_main")
        pr = [("clean", "noise50")]
        if ("p100_clean", PRIMARY) in M:
            fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
            for ax, fb in zip(axs, ["clean", "noise50"]):
                cn = [fb, f"p40_{fb}", f"p100_{fb}"]
                for m in fm:
                    mu = np.array([np.mean(P[(m, c)]) for c in cn]); ci = np.array([boot_ci(P[(m, c)]) for c in cn])
                    ax.errorbar([0, 40, 100], mu, yerr=[mu - ci[:, 0], ci[:, 1] - mu], marker="o", ms=2.5, lw=0.9, capsize=1, color=COL.get(m), label=LAB[m])
                ax.set_xlabel("Contexts with a wholly wrong prior (%)"); ax.set_title("clean feedback" if fb == "clean" else "50% mixed noise", fontsize=7); ax.set_xticks([0, 40, 100])
            axs[0].set_ylabel("Accuracy (%)"); axs[0].legend(frameon=False); save(fig, "prior_wrongness")
    # ---- detection: AUROC of 1 - rho for corrupted-A events, rule rho (B4_plus) vs learned rho (RIFL_learn)
    if not A.no_det:
        from scipy.stats import rankdata
        def auc(v):
            s = np.array([x for x, _ in v]); y = np.array([bool(b) for _, b in v])
            if y.all() or not y.any(): return None
            r = rankdata(s); n1 = y.sum(); return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))
        det = []
        for m in ["B4_plus", "RIFL_learn"]:
            per = defaultdict(list)
            for f in glob.glob(f"runs/{A.hyd}_p*/{m}/*/seed_*/feedback_processing.jsonl"):
                c, seed = f.split("/")[-3], f.split("/")[-2]
                truth = {e["origin_t"]: e["corrupted_A"] for e in map(json.loads, open(f.replace("feedback_processing", "feedback")))}
                v = [(1 - r.get("rho_posterior", r["rho"]), truth[r["origin_true"]]) for r in map(json.loads, open(f)) if r.get("used")]
                a = auc(v)
                if a is not None: per[c].append(a)
            for c, v in per.items(): det.append({"condition": c, "method": m, "n_seeds": len(v), "auroc_mean": float(np.mean(v)), "auroc_sd": float(np.std(v))})
        if det:
            wcsv("detection", det)
            Dd = {(r["condition"], r["method"]): r for r in det}
            dc = sorted({r["condition"] for r in det})
            wtex("detection", "\\begin{tabular}{lcc}\\hline\nCondition & rule $\\rho$ & learned $\\rho$ \\\\\\hline\n" + "\n".join(
                f"{c.replace('_', ' ')}{'$^\\dagger$' if c.startswith('channelB') else ''} & " + " & ".join(f"{Dd[(c, m)]['auroc_mean']:.2f}" if (c, m) in Dd else "--" for m in ["B4_plus", "RIFL_learn"]) + " \\\\" for c in dc) +
                f"\n\\hline\\end{{tabular}}\n% AUROC of $1-\\rho$ for events whose channel A is corrupted, per seed then averaged, {SEEDS_LABEL}."
                " $\\dagger$ channel A is clean in this condition but the simulator labels the B-corrupted events as corrupted, so the"
                " score measures B corruption, which the learned model by design attributes to B, not A.\n")
        else:
            print("detection: no feedback_processing logs found (skipped)")

# ====================================================================== building
if A.bld:
    B = load(A.bld)
    if A.bldref: B.update(load(A.bldref))
    MET = [("mean_reward", 1, "reward"), ("violation_rate", 100, "viol"), ("energy_kwh", 1, "kWh")]
    rows = []
    for (m, c), v in sorted(B.items()):
        r = {"method": m, "condition": c, "n": len(v)}
        for k, s, nme in MET + [("accuracy", 100, "agree"), ("n_escape", 1, "escapes")]:
            x = [s * y[k] for y in v.values() if y.get(k) is not None]
            r[nme + "_mean"] = float(np.mean(x)) if x else None; r[nme + "_sd"] = float(np.std(x, ddof=1)) if len(x) > 1 else None
        rows.append(r)
    wcsv("bld_main", rows)
    print("building:", len(rows), "cells; seeds per cell:", sorted({r["n"] for r in rows}))
    # B4+esc against the raw LLM / vote (feedback-free, so their clean run is the reference in every condition), no escape, B2+esc
    bconds = sorted({c[:-5] for m, c in B if c.endswith("__esc")})
    Bx = dict(B)
    for c in bconds:                                   # alias so that contrast_rows sees one key per condition
        for m, c2 in list(B):
            if m.startswith("B0"): Bx[(m, c)] = B[(m, c2)] if (m, c) not in B else B[(m, c)]
        for m in ["B4_plus", "B2_plus"]:
            if (m, c + "__esc") in B: Bx[(m + "_esc", c)] = B[(m, c + "__esc")]
    pairs = [(PRIMARY, b) for b in ["B0_vanilla", "B0_vote", "B4_plus", "B2_plus_esc"]]
    CR = contrast_rows(Bx, pairs, bconds, MET); wcsv("bld_contrasts", CR)
    C = {(r["b"], r["condition"], r["metric"]): r for r in CR}
    R = {(r["method"], r["condition"]): r for r in rows}
    lines = []
    for lab, m, c in [("Raw LLM", "B0_vanilla", "clean"), ("Vote prior", "B0_vote", "clean")] + \
                     [(f"{LAB[m]}{' esc' if e else ''}, {c}", m, c + ("__esc" if e else "")) for c in bconds for m in ["B2_plus", "B4_plus"] for e in (0, 1)]:
        r = R.get((m, c))
        if r: lines.append(f"{lab.replace('_', ' ')} & {r['reward_mean']:.3f} & {f1(r['viol_mean'])} & {r['kWh_mean']:.0f} \\\\")
    wtex("bld_main", "\\begin{tabular}{lccc}\\hline\nMethod, feedback & Reward & Comfort viol. (\\%) & Energy (kWh) \\\\\\hline\n" + "\n".join(lines) +
         f"\n\\hline\\end{{tabular}}\n% CityLearn 2023, 3 buildings, 720 h, mean over {SEEDS_LABEL}\n")
    lines = []
    for c in bconds:
        for _, b in pairs:
            cells = []
            for _, _, nme in MET:
                r = C.get((b, c, nme))
                cells.append("--" if r is None else (f"{r['diff']:+.3f}" if nme == "reward" else f"{r1(r['diff']):+.1f}") + stars(r["p_wilcoxon_holm"]) + (f" ({r['wins']}/{r['ties']}/{r['losses']})" if r else ""))
            lines.append(f"{c} & vs {LAB[b]} & " + " & ".join(cells) + " \\\\")
    wtex("bld_contrasts", "\\begin{tabular}{llccc}\\hline\nFeedback & Contrast & $\\Delta$ reward & $\\Delta$ viol. (pts) & $\\Delta$ kWh \\\\\\hline\n" + "\n".join(lines) +
         f"\n\\hline\\end{{tabular}}\n% {LAB[PRIMARY]} minus comparator, paired over {SEEDS_LABEL}, W/T/L in brackets (wins = higher value; for viol. and kWh lower is better);"
         " * p<0.05, ** p<0.01, Wilcoxon, Holm over conditions per (contrast, metric)\n")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.2))
    series = [("B0_vanilla", None), ("B4_plus", ""), ("B2_plus", "__esc"), ("B4_plus", "__esc")]
    for ax, (k, s, nme) in zip(axs, MET):
        for j, (m, suf) in enumerate(series):
            mus, cis = [], []
            for c in bconds:
                v = B[(m, "clean")] if suf is None else B[(m, c + suf)]
                x = [s * y[k] for y in v.values()]; mus.append(np.mean(x)); cis.append(boot_ci(x))
            mus, cis = np.array(mus), np.array(cis); key = m + ("_esc" if suf == "__esc" else "")
            ax.bar(np.arange(len(bconds)) + (j - 1.5) * 0.2, mus, 0.2, yerr=[mus - cis[:, 0], cis[:, 1] - mus], color=COL.get(key), label=LAB[key], capsize=1, error_kw={"lw": 0.5})
        ax.set_xticks(range(len(bconds))); ax.set_xticklabels(bconds); ax.set_title({"reward": "Reward", "viol": "Comfort violations (%)", "kWh": "Cooling energy (kWh)"}[nme], fontsize=7)
    lo = min(b.get_height() - 0.05 for b in axs[0].patches); axs[0].set_ylim(max(0, round(lo, 1)), 1.0)   # reward: zoom, bars start above 0
    h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.08))
    save(fig, "building")

print("\n".join(OUT))
