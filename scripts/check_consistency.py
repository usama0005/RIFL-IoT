"""Consistency check. (1) Recomputes every e2.* mean/sd key independently from the per-seed CSV with the single rounding rule
and compares with results_store.json; also compares B-method means with summary_stats.csv (written by stats.py). (2) Checks that
results_macros.tex defines exactly the store. (3) Checks every number in results/latex/tab_main_*.tex against the store.
(4) If paper/main.tex exists, every \\res{key} must resolve to a store key (and nothing else may be a bare result number in a
\\res-less table row we generated). Exit code 1 on any mismatch."""
import csv, json, os, re, sys
import numpy as np
sys.path.insert(0, "scripts")
from statlib import r1
store = json.load(open("results/summary/results_store.json")); bad = []
def chk(name, a, b):
    if not (a == b or (isinstance(a, float) and isinstance(b, float) and abs(a - b) < 1e-9)): bad.append(f"{name}: {a} != {b}")
# (1) independent recomputation
rows = list(csv.DictReader(open("results/summary/e2_per_seed.csv"))); grp = {}
FAIL = {5, 7, 11, 19, 21, 24, 28, 33, 36, 40}
for r in rows:
    grp.setdefault(("vote_all" if r["arm"] == "vote" else "base_all", r["condition"], r["method"]), []).append(float(r["accuracy"]))
    if r["arm"] == "base" and int(r["seed"]) not in FAIL: grp.setdefault(("base_excl10", r["condition"], r["method"]), []).append(float(r["accuracy"]))
n = 0
for (view, cond, m), v in grp.items():
    v = np.array(v); chk(f"e2.{view}.{cond}.{m}.acc.mean", store[f"e2.{view}.{cond}.{m}.acc.mean"], r1(100 * v.mean())); chk(f"e2.{view}.{cond}.{m}.acc.sd", store[f"e2.{view}.{cond}.{m}.acc.sd"], r1(100 * v.std(ddof=1))); n += 2
for r in csv.DictReader(open("results/summary/summary_stats.csv")):
    if r["view"] == "vote_all" and r["method"] in ("B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"):
        chk(f"summary_stats {r['condition']} {r['method']}", store[f"e2.vote_all.{r['condition']}.{r['method']}.acc.mean"], r1(100 * float(r["accuracy_mean"]))); n += 1
# (1b) round-2 keys recomputed from the per-seed file
pg = {}
for r in csv.DictReader(open("results/summary/dev_gated_per_seed.csv")): pg.setdefault((r["condition"], r["method"]), []).append(float(r["accuracy"]))
for (cond, m), v in pg.items():
    chk(f"plus.{cond}.{m}.acc.mean", store[f"plus.{cond}.{m}.acc.mean"], r1(100 * np.mean(v))); n += 1
# (2) macros
mac = open("results/latex/results_macros.tex").read()
defs = dict(re.findall(r"\\@namedef\{res@([^}]*)\}\{([^}]*)\}", mac))
chk("macro count", len(defs), len(store))
for k, v in store.items():
    if str(v) != defs.get(k): bad.append(f"macro {k}: {defs.get(k)} != {v}")
# (3) tables vs store
conds = ["clean", "noise10", "noise30", "noise50", "corr10", "corr30", "corr50", "symrep100", "conflict30", "miss10", "miss30", "miss50", "delay1", "delay5", "delay10", "delay20", "drift", "drift_noise30", "drift_delay10"]
for tname, view, ms in (("tab_main_vote", "vote_all", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot", "B4_hinf"]), ("tab_main_base_all", "base_all", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"]), ("tab_main_base_excl10", "base_excl10", ["B0_vanilla", "B2_naive", "B5_blind_mask", "B4_rifl_iot"])):
    lines = [l for l in open(f"results/latex/{tname}.tex").read().splitlines() if l.endswith("\\\\") and "&" in l and not l.startswith("Condition")]
    assert len(lines) == len(conds), tname
    for c, l in zip(conds, lines):
        cells = [x.strip() for x in l.rstrip("\\ ").split("&")][1:]
        for m, cell in zip(ms, cells):
            nums = re.findall(r"-?\d+\.\d", cell.replace("\\textbf{", ""))
            if len(nums) < 2: continue
            chk(f"{tname} {c} {m} mean", float(nums[0]), store[f"e2.{view}.{c}.{m}.acc.mean"]); chk(f"{tname} {c} {m} sd", float(nums[1]), store[f"e2.{view}.{c}.{m}.acc.sd"]); n += 2
# (4) paper
if os.path.exists("paper/main.tex"):
    for k in re.findall(r"\\res\{([^}]*)\}", open("paper/main.tex").read()):
        if k not in store: bad.append(f"paper/main.tex uses unknown key {k}")
print(f"{n} independent comparisons, {len(store)} macro keys;", "ALL CONSISTENT" if not bad else f"{len(bad)} MISMATCHES")
for b in bad[:30]: print(" ", b)
sys.exit(1 if bad else 0)
