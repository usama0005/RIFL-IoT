"""E4 threshold selection on VALIDATION seeds 100-149 only.
Rule (declared before results): a candidate is eligible if its mean accuracy over the regression conditions
{clean, noise30, drift, drift_noise30} is >= (baseline B4 mean over the same conditions) - 1.0 point; among eligible
candidates pick the highest mean accuracy over {corr30, corr50}. Stage 1: M1 grid (z,k,kappa_h) and M2 variants
(trust / verify / both x ref_rate). Stage 2: best M1 combined with each M2 variant.
usage: select_mitigation.py gen1 | select1 | gen2 | select2"""
import csv, glob, itertools, json, os, shutil, subprocess, sys
from collections import defaultdict
import yaml

TARGET = {"corr30": {"feedback.noise.model": "correlated", "feedback.noise.eta": 0.3},
          "corr50": {"feedback.noise.model": "correlated", "feedback.noise.eta": 0.5}}
REG = {"clean": {}, "noise30": {"feedback.noise.eta": 0.3}, "drift": {"run.schedule": "drift"},
       "drift_noise30": {"run.schedule": "drift", "feedback.noise.eta": 0.3}}
CONDS = {**TARGET, **REG}
M2V = {"trust": dict(trust=True, verify=False), "verify": dict(trust=False, verify=True), "both": dict(trust=True, verify=True)}
NP = 8

def stage1():
    c = {"base": {}}
    for z, k, kh in itertools.product([2.0, 3.0, 4.0], [3, 5, 8], [0.0, 0.2, 0.5]):
        c[f"m1_z{z}_k{k}_kh{kh}"] = {"mitigation.m1.on": True, "mitigation.m1.z": z, "mitigation.m1.k": k, "mitigation.m1.kappa_h": kh}
    for r, (nm, v) in itertools.product([0.01, 0.02, 0.05], M2V.items()):
        c[f"m2_{nm}_r{r}"] = {"mitigation.m2.ref_rate": r, "mitigation.m2.trust": v["trust"], "mitigation.m2.verify": v["verify"]}
    return c

def stage2(best_m1):
    c = {}
    for r, (nm, v) in itertools.product([0.01, 0.02, 0.05], M2V.items()):
        c[f"m1m2_{nm}_r{r}"] = {**best_m1, "mitigation.m2.ref_rate": r, "mitigation.m2.trust": v["trust"], "mitigation.m2.verify": v["verify"]}
    return c

def gen(cands, tag):
    base = yaml.safe_load(open("configs/e4_smoke.yaml"))
    del base["env"], base["run"]
    base["base"] = "../env_default.yaml"; base["methods"] = ["B4_mitigated"]; base["seeds"] = list(range(100, 150))
    names = list(cands)
    os.makedirs("configs/val_mitigation", exist_ok=True)
    for i in range(NP):
        cfg = dict(base); cfg["experiment_id"] = f"e4_val_{tag}_p{i}"
        cfg["llm"] = {**base["llm"], "cache_path": f"/tmp/e4_cache_{tag}_p{i}.sqlite"}
        cfg["conditions"] = {f"{n}__{cn}": {**cond, **cands[n]} for n in names[i::NP] for cn, cond in CONDS.items()}
        yaml.safe_dump(cfg, open(f"configs/val_mitigation/{tag}_p{i}.yaml", "w"), sort_keys=False)
        shutil.copy("cache/hydraulic_llm.sqlite", cfg["llm"]["cache_path"]); os.chmod(cfg["llm"]["cache_path"], 0o644)
    print("wrote", NP, "configs for", len(names), "candidates")

def load(tag):
    acc = defaultdict(list)
    for f in glob.glob(f"results/e4_val_{tag}_p*/summary.csv"):
        for r in csv.DictReader(open(f)):
            cand, cn = r["condition"].split("__"); acc[(cand, cn)].append(float(r["accuracy"]))
    return acc

def select(tag, cands, baseline):
    acc = load(tag); out = []
    for n in cands:
        per = {cn: sum(acc[(n, cn)]) / len(acc[(n, cn)]) for cn in CONDS}
        assert all(len(acc[(n, cn)]) == 50 for cn in CONDS), n
        out.append(dict(candidate=n, per_condition=per, reg=sum(per[c] for c in REG) / 4, target=sum(per[c] for c in TARGET) / 2))
    reg0 = baseline if baseline is not None else None
    return out

if __name__ == "__main__":
    step = sys.argv[1]
    if step == "gen1":
        gen(stage1(), "s1")
    elif step in ("select1", "select2"):
        tag = "s1" if step == "select1" else "s2"
        cands = stage1() if tag == "s1" else json.load(open("results/summary/selection_log.json"))["E4_stage2_candidates"]
        res = select(tag, cands, None)
        if tag == "s1":
            b = next(r for r in res if r["candidate"] == "base"); reg0 = b["reg"]
        else:
            s1 = json.load(open("results/summary/selection_log.json"))["E4_stage1"]; reg0 = s1["baseline"]["reg"]
        for r in res: r["eligible"] = r["reg"] >= reg0 - 0.01
        elig = [r for r in res if r["eligible"] and r["candidate"] != "base"]
        best = max(elig, key=lambda r: r["target"]) if elig else None
        sl = json.load(open("results/summary/selection_log.json"))
        if tag == "s1":
            best_m1 = max([r for r in elig if r["candidate"].startswith("m1_")], key=lambda r: r["target"])
            best_m2 = {nm: max([r for r in elig if r["candidate"].startswith(f"m2_{nm}_")], key=lambda r: r["target"], default=None) for nm in M2V}
            sl["E4_stage1"] = dict(rule=__doc__.split("Rule")[1].split("usage")[0].strip(), baseline=b, results=res,
                                  best_m1=best_m1["candidate"], best_m2={k: (v["candidate"] if v else "NONE ELIGIBLE") for k, v in best_m2.items()})
            c1 = stage1()[best_m1["candidate"]]
            sl["E4_stage2_candidates"] = stage2(c1)
            print("baseline", {k: round(v, 4) for k, v in b["per_condition"].items()})
            for r in sorted(res, key=lambda r: -r["target"])[:8]: print(f'{r["candidate"]:24s} corr {r["target"]:.4f} reg {r["reg"]:.4f} elig {r["eligible"]}')
            print("best M1", best_m1["candidate"], "| best M2 per variant", {k: (v["candidate"] if v else "NONE ELIGIBLE") for k, v in best_m2.items()})
        else:
            sl["E4_stage2"] = dict(results=res)
            for r in sorted(res, key=lambda r: -r["target"])[:6]: print(f'{r["candidate"]:24s} corr {r["target"]:.4f} reg {r["reg"]:.4f} elig {r["eligible"]}')
        json.dump(sl, open("results/summary/selection_log.json", "w"), indent=1)
    elif step == "gen2":
        gen(json.load(open("results/summary/selection_log.json"))["E4_stage2_candidates"], "s2")
