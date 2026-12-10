"""Smoke test: seed 0, 200 steps, prints per-run summary. usage: smoke.py configs/x.yaml [every_nth_condition=1]"""
import os, subprocess, sys, shutil, yaml
src = sys.argv[1]; nth = int(sys.argv[2]) if len(sys.argv) > 2 else 1
cfg = yaml.safe_load(open(src)); cfg["base"] = os.path.join(os.path.dirname(os.path.abspath(src)), cfg["base"])
cfg["seeds"] = [0]; cfg["experiment_id"] = "smoke_" + cfg["experiment_id"]
cfg["env"] = {**cfg.get("env", {}), "schedules": {"smoke": [["P1", 200]]}}
cfg["run"] = {"schedule": "smoke"}
names = list(cfg["conditions"])[::nth]; cfg["conditions"] = {n: cfg["conditions"][n] for n in names}
for n, ov in cfg["conditions"].items():
    if ov.get("run.schedule") == "drift": ov["run.schedule"] = "smoke"
cache = "/tmp/cache_smoke.sqlite"; shutil.copy("cache/hydraulic_llm.sqlite", cache); os.chmod(cache, 0o644)
cfg["llm"] = {**cfg["llm"], "cache_path": cache}
p = "/tmp/launch/smoke.yaml"; os.makedirs("/tmp/launch", exist_ok=True); yaml.safe_dump(cfg, open(p, "w"), sort_keys=False)
out = subprocess.run([sys.executable, "scripts/run.py", "--config", p], capture_output=True, text=True)
for l in out.stdout.splitlines():
    if "seed=" in l: print(" ".join(l.split()[:4]))
if out.returncode: print(out.stderr[-1500:])
