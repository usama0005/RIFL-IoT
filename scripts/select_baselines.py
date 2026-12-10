"""E5 hyperparameter tuning on VALIDATION seeds 100-149 only.
usage: select_baselines.py gen   -> writes configs/val_baselines/<family>.yaml and a launcher list
       select_baselines.py select -> applies the pre-declared rule, writes selection_log.json key E5_bandit_tuning
Rule (declared before results): score = mean accuracy over {clean, noise30, noise50, delay10, drift}
(50 seeds each); pick the highest score per family; ties -> first candidate in grid order."""
import glob, itertools, json, os, sys, csv
from collections import defaultdict
import yaml

CONDS = {"clean": {}, "noise30": {"feedback.noise.eta": 0.3}, "noise50": {"feedback.noise.eta": 0.5},
         "delay10": {"feedback.delay": 10}, "drift": {"run.schedule": "drift"}}
GRIDS = {
    "ucb1": {"c": [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0]},
    "ucb_delay": {"c": [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0]},
    "ucb_rho": {"c": [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1.0]},
    "swucb": {"c": [0.05, 0.25, 0.5], "window": [50, 100, 200, 500, 1000]},
    "ts": {"prior": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]},
    "ts_rho": {"prior": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0]},
    "exp3p": {"eta": [0.05, 0.2, 1.0], "gamma": [0.01, 0.05, 0.1, 0.2, 0.3], "bonus": [0.0, 0.02]},
    "mlaae": {"c": [0.05, 0.1, 0.25, 0.5, 1.0]},
    "barbar": {"lam": [0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0]},
}

def cand_name(kind, hp):
    return "_".join(f"{k}{v}" for k, v in hp.items())

def candidates(kind):
    ks = list(GRIDS[kind])
    return [dict(zip(ks, vals)) for vals in itertools.product(*GRIDS[kind].values())]

def base_cfg():
    return yaml.safe_load(open("configs/e5_smoke.yaml"))

if sys.argv[1] == "gen":
    os.makedirs("configs/val_baselines", exist_ok=True)
    for kind in GRIDS:
        cfg = base_cfg()
        cfg["experiment_id"] = f"e5_val_{kind}"
        cfg["env"] = {"schedules": {}}; del cfg["env"]; del cfg["run"]
        cfg["la"] = {"warmup": {"mode": "vote", "k": 9}}
        cfg["llm"]["cache_path"] = f"/tmp/e5_cache_{kind}.sqlite"
        cfg["methods"] = [f"E5_{kind}"]
        cfg["seeds"] = list(range(100, 150))
        conds = {}
        for hp in candidates(kind):
            for cn, ov in CONDS.items():
                conds[f"{cand_name(kind, hp)}__{cn}"] = {**ov, **{f"e5.{kind}.{k}": v for k, v in hp.items()}}
        cfg["conditions"] = conds
        yaml.safe_dump(cfg, open(f"configs/val_baselines/{kind}.yaml", "w"), sort_keys=False)
    print("wrote", len(GRIDS), "configs")
else:
    log, chosen = {}, {}
    for kind in GRIDS:
        rows = [r for f in glob.glob(f"results/e5_val_{kind}/summary.csv") + glob.glob(f"results/e5_val_{kind}_p*/summary.csv") for r in csv.DictReader(open(f))]
        acc = defaultdict(list)
        for r in rows:
            cand, cn = r["condition"].split("__")
            acc[(cand, cn)].append(float(r["accuracy"]))
        res = []
        for hp in candidates(kind):
            nm = cand_name(kind, hp)
            per = {cn: sum(acc[(nm, cn)]) / len(acc[(nm, cn)]) for cn in CONDS}
            assert all(len(acc[(nm, cn)]) == 50 for cn in CONDS), (kind, nm)
            res.append(dict(hp=hp, per_condition=per, score=sum(per.values()) / len(per)))
        best = max(res, key=lambda r: r["score"])   # max returns first on ties
        log[kind] = dict(candidates=res, chosen=best["hp"], chosen_score=best["score"])
        chosen[kind] = best["hp"]
        print(f"{kind:10s} chosen {best['hp']} score {best['score']:.4f}  (grid {len(res)}, worst {min(r['score'] for r in res):.4f})")
    sl = json.load(open("results/summary/selection_log.json"))
    sl["E5_bandit_tuning"] = dict(rule=__doc__.split("Rule")[1].strip(), validation_seeds="100-149", results=log)
    sl["E5_FROZEN_HP"] = chosen
    sl["E5_context_classifier"] = dict(kind="centroid", reason="tie on calibration-pool leave-one-out accuracy (0.9991 both); simpler model chosen",
                                      calib_loo_acc=0.9991)
    json.dump(sl, open("results/summary/selection_log.json", "w"), indent=1)
