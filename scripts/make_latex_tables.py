"""LaTeX table bodies, generated from the test-seed CSVs (no number is typed by hand).

Writes results/latex/<name>.tex.
Every value uses statlib.r1 (one decimal, half up). usage: python scripts/make_latex_tables.py"""
import csv, os, sys
from collections import defaultdict
sys.path.insert(0, "scripts")
from statlib import r1

T = "results/tables"; OUT = "results/latex"; os.makedirs(OUT, exist_ok=True)


def rd(name): return list(csv.DictReader(open(f"{T}/{name}.csv")))
def f1(x): return f"{r1(x):.1f}"
def f3(x): return f"{x:.3f}"
def sg(x): return ("+" if r1(x) > 0 else ("$-$" if r1(x) < 0 else "")) + f"{abs(r1(x)):.1f}"
def st(p): return "$^{\\ast\\ast}$" if p < 0.01 else ("$^{\\ast}$" if p < 0.05 else "")
def put(name, s): open(f"{OUT}/{name}.tex", "w").write(s.strip() + "\n"); print("wrote", name)


HM = {(r["condition"], r["method"]): r for r in rd("test_hyd_main")}
CN = {"clean": "Clean", "noise10": "Noise 10", "noise30": "Noise 30", "noise50": "Noise 50", "conflict30": "Conflict 30",
      "miss10": "Missing 10", "miss30": "Missing 30", "miss50": "Missing 50", "delay1": "Delay 1", "delay5": "Delay 5",
      "delay10": "Delay 10", "delay20": "Delay 20", "mixedhard_30": "Mixed-hard 30", "mixedhard_50": "Mixed-hard 50",
      "rigfault_30": "Rig fault 30", "rigfault_50": "Rig fault 50", "inrange_shift_30": "In-range shift 30",
      "jitter_stuck_30": "Jittered stuck 30", "independent_both_50": "Both channels 50", "add_spike_30": "Spike 0.4, 30",
      "channelB_indep_50": "Channel B fault 50", "targeted_A_10": "Adversary A 10", "targeted_A_30": "Adversary A 30",
      "targeted_10": "Adversary AB 10", "targeted_30": "Adversary AB 30", "corr10": "Correlated 10", "corr30": "Correlated 30",
      "corr50": "Correlated 50", "symrep100": "Sym.\\ repl.\\ 100", "drift": "Drift", "drift_noise30": "Drift + noise 30",
      "drift_delay10": "Drift + delay 10", "clean_ref": "Clean, ref.", "noise50_ref": "Noise 50, ref.", "drift_ref": "Drift, ref.",
      "corr10_ref": "Correlated 10, ref.", "corr30_ref": "Correlated 30, ref.", "corr50_ref": "Correlated 50, ref.",
      "symrep100_ref": "Sym.\\ repl.\\ 100, ref.", "p40_clean": "Wrong prior 40, clean", "p40_noise50": "Wrong prior 40, noise 50",
      "p100_clean": "Wrong prior 100, clean", "p100_noise50": "Wrong prior 100, noise 50"}
ACC = lambda c, m: float(HM[(c, m)]["acc_mean"])
SD = lambda c, m: float(HM[(c, m)]["acc_sd"])

# ---------------------------------------------------------------- main hydraulic table (mean +- sd)
MAIN_C = ["clean", "noise10", "noise30", "noise50", "conflict30", "miss50", "delay20", "mixedhard_50", "rigfault_50",
          "inrange_shift_30", "jitter_stuck_30", "independent_both_50", "targeted_A_30", "corr10", "corr30", "drift", "drift_noise30"]
MAIN_M = ["B0_vanilla", "B0_vote", "B2_naive", "B5_blind_mask", "B4_rifl_iot", "B2_plus", "B5_plus", "B4_plus", "B4_plus_esc"]
LRN = MAIN_M[2:]
rows = []
for c in MAIN_C:
    best = max(r1(ACC(c, m)) for m in LRN)
    cells = []
    for m in MAIN_M:
        s = f"{f1(ACC(c, m))}\\pm{f1(SD(c, m))}"
        cells.append(f"$\\mathbf{{{s}}}$" if m in LRN and r1(ACC(c, m)) == best else f"${s}$")
    rows.append(CN[c] + " & " + " & ".join(cells) + "\\\\")
put("tab_main", "\\begin{tabular}{@{}lccccccccc@{}}\n\\toprule\n\\textbf{Condition} & \\textbf{LLM} & \\textbf{Vote} & \\textbf{B2} & "
    "\\textbf{B5} & \\textbf{B4} & \\textbf{B2+} & \\textbf{B5+} & \\textbf{B4+} & \\textbf{B4+esc}\\\\\n\\midrule\n" + "\n".join(rows) +
    "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- full hydraulic table (appendix)
FULL_M = [("B0_vanilla", "LLM"), ("B0_vote", "Vote"), ("B2_naive", "B2"), ("B5_blind_mask", "B5"), ("B4_rifl_iot", "B4"),
          ("B2_plus", "B2+"), ("B5_plus", "B5+"), ("B4_plus", "B4+"), ("RIFL_learn", "B4+L"), ("B2_plus_esc", "B2+esc"),
          ("B5_plus_esc", "B5+esc"), ("B4_plus_esc", "B4+esc")]
order = ["clean", "noise10", "noise30", "noise50", "conflict30", "miss10", "miss30", "miss50", "delay1", "delay5", "delay10", "delay20",
         "add_spike_30", "inrange_shift_30", "jitter_stuck_30", "mixedhard_30", "mixedhard_50", "rigfault_30", "rigfault_50",
         "independent_both_50", "channelB_indep_50", "targeted_A_10", "targeted_A_30", "targeted_10", "targeted_30", "corr10", "corr30",
         "corr50", "symrep100", "drift", "drift_noise30", "drift_delay10", "clean_ref", "noise50_ref", "corr10_ref", "corr30_ref",
         "corr50_ref", "symrep100_ref", "drift_ref", "p40_clean", "p40_noise50", "p100_clean", "p100_noise50"]
assert len(order) == 43 and set(order) == {c for c, _ in HM}
rows = [CN[c] + " & " + " & ".join(f1(ACC(c, m)) for m, _ in FULL_M) + "\\\\" for c in order]
put("tab_full", "\\begin{tabular}{@{}l" + "c" * len(FULL_M) + "@{}}\n\\toprule\n\\textbf{Condition} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in FULL_M) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- regret (appendix)
REG_C = ["clean", "noise30", "noise50", "conflict30", "miss50", "delay20", "mixedhard_50", "targeted_A_30", "corr30", "drift",
         "p40_clean", "p100_clean"]
REG_M = [("B0_vanilla", "LLM"), ("B0_vote", "Vote"), ("B2_plus", "B2+"), ("B5_plus", "B5+"), ("B4_plus", "B4+"), ("B2_plus_esc", "B2+esc"),
         ("B4_plus_esc", "B4+esc")]
rows = [CN[c] + " & " + " & ".join(f1(float(HM[(c, m)]["regret_mean"])) for m, _ in REG_M) + "\\\\" for c in REG_C]
put("tab_regret", "\\begin{tabular}{@{}l" + "c" * len(REG_M) + "@{}}\n\\toprule\n\\textbf{Condition} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in REG_M) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- detection: rule vs learned rho, with accuracy
DET = defaultdict(dict)
for r in rd("test_detection"):
    DET[r["condition"]][r["method"]] = float(r["auroc_mean"])
DET_C = [("noise30", "Matched mixture 30"), ("noise50", "Matched mixture 50"), ("conflict30", "Conflict 30"), ("mixedhard_30", "Mixed-hard 30"),
         ("mixedhard_50", "Mixed-hard 50"), ("inrange_shift_30", "In-range shift 30"), ("jitter_stuck_30", "Jittered stuck 30"),
         ("rigfault_30", "Rig fault 30"), ("rigfault_50", "Rig fault 50"), ("independent_both_50", "Both channels 50"),
         ("targeted_A_30", "Adversary A 30"), ("corr30", "Correlated 30"), ("corr30_ref", "Correlated 30, 5\\% ref."),
         ("targeted_30", "Adversary AB 30")]
rows = []
for c, lab in DET_C:
    a, b = DET[c]["B4_plus"], DET[c]["RIFL_learn"]
    rows.append(f"{lab} & {a:.2f} & {b:.2f} & {f1(ACC(c, 'B4_plus'))} & {f1(ACC(c, 'RIFL_learn'))}\\\\")
put("tab_detect", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n & \\multicolumn{2}{c}{\\textbf{AUROC}} & \\multicolumn{2}{c}{\\textbf{Accuracy (\\%)}}\\\\\n"
    "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\n\\textbf{Suite} & \\textbf{Rule $\\rho$} & \\textbf{Learned $\\rho$} & \\textbf{B4+} & \\textbf{B4+L}\\\\\n"
    "\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- baselines
BL = {(r["condition"], r["method"]): float(r["acc_mean"]) for r in rd("test_baselines")}
BL_C = [("clean", "Clean"), ("noise30", "Noise 30"), ("noise50", "Noise 50"), ("miss50", "Miss.\\ 50"), ("delay20", "Delay 20"),
        ("mixedhard_30", "Mixed-hard 30"), ("targeted_A_30", "Adv.\\ A 30"), ("corr30", "Corr.\\ 30"), ("drift", "Drift"),
        ("drift_noise30", "Drift + noise 30")]
BL_M = [("E5_ucb1", "UCB1"), ("E5_ucb_delay", "Delay-adjusted UCB"), ("E5_swucb", "Sliding-window UCB"), ("E5_median_ucb", "Median UCB"),
        ("E5_ucb_rho", "UCB + $\\rho$"), ("E5_ts_rho", "TS + $\\rho$"), ("E5_mlaae", "Multi-layer elimination"), ("E5_exp3p", "Exp3.P"),
        ("E5_barbar", "BARBAR")]
rows = [lab + " & " + " & ".join(f1(BL[(c, m)]) for c, _ in BL_C) + "\\\\" for m, lab in BL_M]
rows.append("\\midrule")
for m, lab in [("B4_plus", "B4+ (anchored)"), ("B4_plus_esc", "B4+esc (with escape)")]:
    rows.append(lab + " & " + " & ".join(f"\\textbf{{{f1(ACC(c, m))}}}" if r1(ACC(c, m)) >= max(r1(BL[(c, mm)]) for mm, _ in BL_M) else f1(ACC(c, m))
                                         for c, _ in BL_C) + "\\\\")
put("tab_baselines", "\\begin{tabular}{@{}l" + "c" * len(BL_C) + "@{}}\n\\toprule\n\\textbf{Method} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in BL_C) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- contribution isolation and wrong prior
ISO_C = [("clean", "Clean"), ("noise50", "Noise 50"), ("targeted_A_30", "Adv.\\ A 30"), ("p40_clean", "Wrong 40"),
         ("p100_clean", "Wrong 100"), ("p40_noise50", "Wrong 40, n.\\ 50"), ("p100_noise50", "Wrong 100, n.\\ 50")]
ISO_M = [("B0_vanilla", "Unadapted LLM (B0)"), ("B0_vote", "Vote prior, no learning"), ("B2_naive", "Vote + naive learning (B2)"),
         ("B4_rifl_iot", "Vote + reliability (B4)"), ("B2_plus", "Vote + gate, naive (B2+)"), ("B4_plus", "Vote + gate + reliability (B4+)"),
         ("B2_plus_esc", "B2+ with escape (B2+esc)"), ("B4_plus_esc", "B4+ with escape (B4+esc)")]
rows = [lab + " & " + " & ".join(f1(ACC(c, m)) for c, _ in ISO_C) + "\\\\" for m, lab in ISO_M]
put("tab_iso", "\\begin{tabular}{@{}l" + "c" * len(ISO_C) + "@{}}\n\\toprule\n\\textbf{Configuration} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in ISO_C) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- other LLMs (hydraulic) + building with 1.5B
LLM_ROWS = {(r["model"], r["condition"], r["method"]): r for r in rd("test_llms")}
MODS = [("Qwen2.5-7B (AWQ)", "Qwen2.5-7B"), ("Llama-3.1-8B (FP8)", "Llama-3.1-8B"), ("Qwen2.5-3B", "Qwen2.5-3B"), ("Qwen2.5-1.5B", "Qwen2.5-1.5B")]
rows = []
for mk, lab in MODS:
    perc = 100 * float(LLM_ROWS[(mk, "clean", "B0_vanilla")]["perception_acc"])
    a = lambda c, m: f1(float(LLM_ROWS[(mk, c, m)]["acc_mean"]))
    rows.append(f"{lab} & {f1(perc)} & {a('clean', 'B0_vanilla')} & {a('clean', 'B0_vote')} & {a('clean', 'B4_plus')} & "
                f"{a('clean', 'B4_plus_esc')} & {a('noise50', 'B4_plus_esc')} & {a('p100_clean', 'B4_plus')} & {a('p100_clean', 'B4_plus_esc')}\\\\")
put("tab_llms", "\\begin{tabular}{@{}lcccccccc@{}}\n\\toprule\n & & \\multicolumn{4}{c}{\\textbf{Clean feedback}} & \\textbf{Noise 50} & "
    "\\multicolumn{2}{c}{\\textbf{Wrong prior 100}}\\\\\n\\cmidrule(lr){3-6}\\cmidrule(lr){7-7}\\cmidrule(lr){8-9}\n"
    "\\textbf{LLM} & \\textbf{Perc.} & \\textbf{LLM} & \\textbf{Vote} & \\textbf{B4+} & \\textbf{B4+esc} & \\textbf{B4+esc} & \\textbf{B4+} & "
    "\\textbf{B4+esc}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- building
BM = {(r["method"], r["condition"]): r for r in rd("test_bld_main")}
BCOND = [("clean", "Clean"), ("noise50", "Noise 50"), ("corr30", "Correlated 30")]
BMET = [("B2_plus", "", "B2+"), ("B4_plus", "", "B4+"), ("B2_plus", "__esc", "B2+esc"), ("B4_plus", "__esc", "B4+esc")]
def bcell(r): return f"{f3(float(r['reward_mean']))} & {f1(float(r['viol_mean']))} & {float(r['kWh_mean']):.0f}"
rows = []
for m, lab in [("B0_vanilla", "Unadapted LLM"), ("B0_vote", "Vote prior")]:
    rows.append(lab + " & " + " & ".join([bcell(BM[(m, "clean")])] * 3) + "\\\\")
for m, suf, lab in BMET:
    rows.append(lab + " & " + " & ".join(bcell(BM[(m, c + suf)]) for c, _ in BCOND) + "\\\\")
put("tab_building", "\\begin{tabular}{@{}l" + "ccc" * 3 + "@{}}\n\\toprule\n & " +
    " & ".join(f"\\multicolumn{{3}}{{c}}{{\\textbf{{{l}}}}}" for _, l in BCOND) + "\\\\\n" +
    "".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(3)) + "\n\\textbf{Method} & " +
    " & ".join(["Reward & Viol.\\,\\% & kWh"] * 3) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# building contrasts of B4+esc (appendix)
BC = rd("test_bld_contrasts")
rows = []
for c, lab in BCOND:
    for b, bl in [("B0_vanilla", "LLM"), ("B0_vote", "Vote"), ("B4_plus", "B4+"), ("B2_plus_esc", "B2+esc")]:
        cell = []
        for met, scale, fmt in [("reward", 1, "{:+.3f}"), ("viol", 1, None), ("kWh", 1, "{:+.0f}")]:
            r = [x for x in BC if x["condition"] == c and x["b"] == b and x["metric"] == met]
            if not r: cell.append("---"); continue
            r = r[0]; d = float(r["diff"])
            v = fmt.format(d).replace("-", "$-$") if fmt else sg(d)
            cell.append(f"{v}{st(float(r['p_wilcoxon_holm']))} ({r['wins']}/{r['ties']}/{r['losses']})")
        rows.append(f"{lab} & vs {bl} & " + " & ".join(cell) + "\\\\")
put("tab_bld_contrasts", "\\begin{tabular}{@{}llccc@{}}\n\\toprule\n\\textbf{Feedback} & \\textbf{Contrast} & \\textbf{$\\Delta$ reward} & "
    "\\textbf{$\\Delta$ viol.\\ (pts)} & \\textbf{$\\Delta$ kWh}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- paired contrasts (appendix)
HC = rd("test_hyd_contrasts")
PC = rd("test_paper_contrasts")
def ctab(src, a, bs, conds):
    out = []
    for c in conds:
        cell = []
        for b in bs:
            r = [x for x in src if x["a"] == a and x["b"] == b and x["condition"] == c and x.get("metric", "acc") == "acc"]
            if not r: cell.append("---"); continue
            r = r[0]
            cell.append(f"{sg(float(r['diff']))}{st(float(r['p_wilcoxon_holm']))} ({r['wins']}/{r['ties']}/{r['losses']})")
        out.append(CN[c] + " & " + " & ".join(cell) + "\\\\")
    return out
rows = ctab(PC, "B4_plus", ["B0_vanilla", "B0_vote", "B2_plus", "B5_plus"], order)
put("tab_stats_b4p", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n\\textbf{Condition} & \\textbf{vs LLM} & \\textbf{vs Vote} & \\textbf{vs B2+} & "
    "\\textbf{vs B5+}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
rows = ctab(HC, "B4_plus_esc", ["B0_vanilla", "B0_vote", "B4_plus", "B2_plus_esc"], order)
put("tab_stats_esc", "\\begin{tabular}{@{}lcccc@{}}\n\\toprule\n\\textbf{Condition} & \\textbf{vs LLM} & \\textbf{vs Vote} & \\textbf{vs B4+} & "
    "\\textbf{vs B2+esc}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- severity sweeps and coupled environment (appendix)
SV = {(r["condition"], r["method"]): float(r["mean"]) for r in rd("test_sev")}
svc = sorted({c for c, _ in SV})
SVM = [("B2_naive", "B2"), ("B4_rifl_iot", "B4"), ("B4_plus", "B4+"), ("B2_plus_esc", "B2+esc"), ("B4_plus_esc", "B4+esc")]
def svname(c):
    c = c.replace("sweep_", "").replace("add_spike", "spike").replace("stuck_jitter", "stuck jitter").replace("channelB_indep", "channel B fault")
    c = c.replace("independent_both", "both channels").replace("inrange_shift", "in-range shift").replace("jitter_stuck", "jittered stuck")
    c = c.replace("mixedhard", "mixed-hard").replace("rigfault", "rig fault").replace("_", " ")
    return c[0].upper() + c[1:]
rows = [svname(c) + " & " + " & ".join(f1(SV[(c, m)]) if (c, m) in SV else "---" for m, _ in SVM) + "\\\\" for c in svc]
put("tab_sev", "\\begin{tabular}{@{}l" + "c" * len(SVM) + "@{}}\n\\toprule\n\\textbf{Fault, level} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in SVM) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
CP = {(r["condition"], r["method"]): float(r["mean"]) for r in rd("test_cpl")}
CPM = [("B0_vanilla", "LLM"), ("B0_vote", "Vote"), ("B2_naive", "B2"), ("B4_rifl_iot", "B4"), ("B4_plus", "B4+"), ("B2_plus_esc", "B2+esc"),
       ("B4_plus_esc", "B4+esc"), ("E5_ucb_delay", "UCB-delay"), ("E5_ucb_rho", "UCB+$\\rho$"), ("E5_swucb", "SW-UCB")]
rows = [CN.get(c, c) + " & " + " & ".join(f3(CP[(c, m)]) for m, _ in CPM) + "\\\\" for c in ["clean", "noise30", "noise50", "corr30"]]
put("tab_coupled", "\\begin{tabular}{@{}l" + "c" * len(CPM) + "@{}}\n\\toprule\n\\textbf{Cond.} & " +
    " & ".join(f"\\textbf{{{l}}}" for _, l in CPM) + "\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")

# ---------------------------------------------------------------- learner minus vote-only, all seeds and wrong-prior strata (appendix)
IV = {(r["condition"], r["method"]): r for r in rd("test_vote_gain")}
rows = []
for c in order:
    cell = []
    for m in ["B4_plus", "B4_plus_esc"]:
        r = IV[(c, m)]
        cell += [f"{sg(float(r['diff']))}{st(float(r['p_wilcoxon_holm']))}", f"{sg(float(r['wrong_diff']))} [{r['n_wrong_strata']}]"]
    rows.append(CN[c] + f" & {f1(float(IV[(c, 'B4_plus')]['acc_vote']))} & " + " & ".join(cell) + "\\\\")
put("tab_vote", "\\begin{tabular}{@{}lccccc@{}}\n\\toprule\n & & \\multicolumn{2}{c}{\\textbf{B4+ $-$ Vote}} & \\multicolumn{2}{c}{\\textbf{B4+esc $-$ Vote}}\\\\\n"
    "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n\\textbf{Condition} & \\textbf{Vote} & \\textbf{All} & \\textbf{Wrong prior} & \\textbf{All} & "
    "\\textbf{Wrong prior}\\\\\n\\midrule\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}")
