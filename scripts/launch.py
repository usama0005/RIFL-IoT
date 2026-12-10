"""Split a config's conditions across N processes (experiment ids <id>_p<i>), run them in parallel, wait.
usage: launch.py configs/x.yaml [N=8] [--split-seeds] [--seeds a b ...] [--eid NAME] [--shared-cache PATH].
--eid overrides the experiment id (e.g. a validation dry run of a frozen test config). --shared-cache makes all
processes of a hydraulic run share one WAL cache (initialised from cache/hydraulic_llm.sqlite if missing), so each new prompt
is sent to the LLM once. Results: results/<id>_p*/summary.csv, runs/<id>_p*/."""
import os, shutil, subprocess, sys, yaml
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rifl_iot.utils.config import load_config
cfg_path = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 8
cfg = yaml.safe_load(open(cfg_path)); base_dir = os.path.dirname(os.path.abspath(cfg_path))
cfg["base"] = os.path.join(base_dir, cfg["base"]) if not os.path.isabs(cfg["base"]) else cfg["base"]
if "--seeds" in sys.argv:
    cfg["seeds"] = []
    for x in sys.argv[sys.argv.index("--seeds") + 1:]:
        if not x.isdigit(): break
        cfg["seeds"].append(int(x))
full = load_config(cfg_path); BUILD = bool(full.get("building")); I7_CACHE = (full.get("llm") or {}).get("cache_path")
if "--eid" in sys.argv: cfg["experiment_id"] = sys.argv[sys.argv.index("--eid") + 1]
SHARED = sys.argv[sys.argv.index("--shared-cache") + 1] if "--shared-cache" in sys.argv else None
if SHARED and not os.path.exists(SHARED):
    shutil.copy("cache/hydraulic_llm.sqlite", SHARED); os.chmod(SHARED, 0o644)
eid = cfg["experiment_id"]; names = list(cfg["conditions"]); procs = []
os.makedirs("/tmp/launch", exist_ok=True)
# jobs: conditions round-robin; when there are fewer conditions than processes (and --split-seeds is given), each
# condition's seeds are also split into chunks so that all N processes are used
if "--split-seeds" in sys.argv and len(names) < N:
    k = max(1, N // len(names)); seeds = list(cfg["seeds"])
    jobs = [([n], seeds[j::k]) for n in names for j in range(k)]
else:
    N = min(N, len(names)); jobs = [(names[i::N], list(cfg["seeds"])) for i in range(N)]
N = len(jobs)
for i, (cn, sd) in enumerate(jobs):
    c = dict(cfg); c["experiment_id"] = f"{eid}_p{i}"; c["seeds"] = sd
    c["conditions"] = {n: cfg["conditions"][n] for n in cn}
    if BUILD or SHARED:      # one cache shared by all processes (WAL), so every new prompt is asked once
        cache = os.path.abspath(SHARED or I7_CACHE)
    else:
        cache = f"/tmp/cache_{eid}_p{i}.sqlite"; shutil.copy("cache/hydraulic_llm.sqlite", cache); os.chmod(cache, 0o644)
    c["llm"] = {**cfg.get("llm", {}), "cache_path": cache}
    p = f"/tmp/launch/{eid}_p{i}.yaml"; yaml.safe_dump(c, open(p, "w"), sort_keys=False)
    shutil.rmtree(f"runs/{eid}_p{i}", ignore_errors=True); shutil.rmtree(f"results/{eid}_p{i}", ignore_errors=True)
    procs.append(subprocess.Popen([sys.executable, "scripts/run.py", "--config", p], stdout=open(f"/tmp/launch/{eid}_p{i}.log", "w"), stderr=subprocess.STDOUT))
rc = [p.wait() for p in procs]
if BUILD:
    import sqlite3
    print("building shared cache:", sqlite3.connect(I7_CACHE).execute("select count(*) from cache").fetchone()[0], "prompts")
bad = [i for i, r in enumerate(rc) if r != 0]
print(eid, "finished;", len(names), "conditions on", N, "procs; failed procs:", bad)
sys.exit(1 if bad else 0)
