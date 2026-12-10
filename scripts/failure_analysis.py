#!/usr/bin/env python
"""E1a: per-seed analysis of the Degraded-context convergence failure (clean, n=50, dev_base logs).
d_hat is not logged, so it is replayed from feedback_processing.jsonl with the Pursuit update
d[a] += 0.1 * rho_eff * w * (beta - d[a]) starting at 0.5."""
import csv, json, os, collections
import numpy as np

ROOT, OUT = "runs/dev_base", "results/summary/e1a"
METHODS = ["B2_naive", "B4_rifl_iot", "B5_blind_mask"]
D, ORACLE = 1, 2
os.makedirs(OUT, exist_ok=True)

def load(m, s):
    base = f"{ROOT}/{m}/clean/seed_{s}"
    steps = [json.loads(l) for l in open(f"{base}/steps.jsonl")]
    fp = [json.loads(l) for l in open(f"{base}/feedback_processing.jsonl")]
    return steps, [r for r in fp if r.get("used")]

def replay_degraded(used):
    d = np.full(4, 0.5)
    snaps = []
    for r in used:
        if r["context"] != "degraded":
            continue
        a = r["action"]
        rw = r.get("rho_eff", r["rho"]) * r["w"]
        d[a] += 0.1 * rw * (r["beta"] - d[a])
        snaps.append((r["arrival_t"], d.copy()))
    return snaps

def d_at(snaps, t):
    last = np.full(4, 0.5)
    for ta, d in snaps:
        if ta <= t:
            last = d
        else:
            break
    return last

rows = []
for m in METHODS:
    for s in range(50):
        steps, used = load(m, s)
        acc = float(np.mean([x["correct"] for x in steps]))
        last = steps[-1]["agent_state"].get("degraded")
        p_or_end = last[ORACLE] if last else float("nan")
        deg = [x for x in steps if x["llm_context"] == D]
        deg_t = [x["t"] for x in deg]
        lock_t = None
        for x in steps:
            st = x["agent_state"].get("degraded")
            if st and st[3] > 0.9:
                lock_t = x["t"]
                break
        snaps = replay_degraded(used)
        d_lock = d_at(snaps, lock_t) if lock_t is not None else np.full(4, np.nan)
        d_end = snaps[-1][1] if snaps else np.full(4, 0.5)
        first20 = deg[:20]
        b2 = [round(r["beta"], 2) for r in used if r["context"] == "degraded" and r["action"] == 2][:5]
        b3 = [round(r["beta"], 2) for r in used if r["context"] == "degraded" and r["action"] == 3][:5]
        mix = [float(np.mean([x["llm_context"] == c for x in steps[:100]])) for c in range(3)]
        rows.append(dict(
            method=m, seed=s, acc=round(acc, 4), p_oracle_end=round(float(p_or_end), 3),
            failed_acc=int(acc < 0.70), failed_p=int(p_or_end < 0.5),
            first_deg_t=deg_t[0] if deg_t else -1, deg_visits_first100=sum(1 for t in deg_t if t < 100),
            a2_pulls_first20=sum(1 for x in first20 if x["action"] == 2),
            a3_pulls_first20=sum(1 for x in first20 if x["action"] == 3),
            lock_t=-1 if lock_t is None else lock_t,
            deg_visits_to_lock=sum(1 for t in deg_t if lock_t is not None and t <= lock_t) if lock_t is not None else -1,
            dhat_A2_at_lock=round(float(d_lock[2]), 3), dhat_A3_at_lock=round(float(d_lock[3]), 3),
            dhat_A0_at_lock=round(float(d_lock[0]), 3), dhat_A2_end=round(float(d_end[2]), 3), dhat_A3_end=round(float(d_end[3]), 3),
            first5_beta_A2=str(b2), first5_beta_A3=str(b3),
            mix_healthy_first100=round(mix[0], 2), mix_degraded_first100=round(mix[1], 2), mix_critical_first100=round(mix[2], 2)))

with open(f"{OUT}/per_seed.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print("\n=====ACCURACY HISTOGRAM (bins of 5 points, n=50 seeds)=====")
for m in METHODS:
    acc = np.array([r["acc"] for r in rows if r["method"] == m]) * 100
    h, e = np.histogram(acc, bins=np.arange(0, 105, 5))
    print(m, " ".join(f"{int(a)}-{int(b)}:{c}" for a, b, c in zip(e[:-1], e[1:], h) if c))
    print("   sorted accuracies below 90:", [round(a, 1) for a in sorted(acc) if a < 90])

print("\n=====FAILURE DEFINITIONS (count of seeds)=====")
for m in METHODS:
    rm = [r for r in rows if r["method"] == m]
    both = sum(1 for r in rm if r["failed_acc"] and r["failed_p"])
    print(f"{m:<14} acc<0.70: {sum(r['failed_acc'] for r in rm):>2}   p(oracle)<0.5 at end: {sum(r['failed_p'] for r in rm):>2}   both: {both}")

print("\n=====MEDIANS, FAILED (acc<0.70) vs OK=====")
feats = ["first_deg_t", "deg_visits_first100", "a2_pulls_first20", "a3_pulls_first20", "deg_visits_to_lock",
         "dhat_A2_at_lock", "dhat_A3_at_lock", "dhat_A0_at_lock", "mix_degraded_first100"]
for m in METHODS:
    rm = [r for r in rows if r["method"] == m]
    print(m)
    for ft in feats:
        fa = [r[ft] for r in rm if r["failed_acc"] and r[ft] != -1 and r[ft] == r[ft]]
        ok = [r[ft] for r in rm if not r["failed_acc"] and r[ft] != -1 and r[ft] == r[ft]]
        print(f"   {ft:<22} failed median={np.median(fa) if fa else float('nan'):8.3f} (n={len(fa)})   ok median={np.median(ok) if ok else float('nan'):8.3f} (n={len(ok)})")

print("\n=====PER-SEED TABLE, B2 and B4 seeds that fail in either method=====")
bad = sorted(set(r["seed"] for r in rows if r["failed_acc"] and r["method"] in ("B2_naive", "B4_rifl_iot")))
for s in bad:
    for m in ("B2_naive", "B4_rifl_iot"):
        r = [x for x in rows if x["method"] == m and x["seed"] == s][0]
        print(f"seed {s:>2} {m[:2]} acc={r['acc']:.3f} first_deg_t={r['first_deg_t']:>3} a2/a3 first20={r['a2_pulls_first20']}/{r['a3_pulls_first20']} "
              f"lock_t={r['lock_t']:>4} visits_to_lock={r['deg_visits_to_lock']:>3} d(A0/A2/A3)@lock={r['dhat_A0_at_lock']}/{r['dhat_A2_at_lock']}/{r['dhat_A3_at_lock']} betaA2={r['first5_beta_A2']} betaA3={r['first5_beta_A3']}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    rng = np.random.default_rng(0)
    for failed, col, lab in ((0, "tab:blue", "healthy seed"), (1, "tab:red", "failed seed")):
        sel = [r for r in rows if r["method"] == "B2_naive" and r["failed_acc"] == failed]
        ax.scatter([r["deg_visits_first100"] + rng.uniform(-.15, .15) for r in sel],
                   [r["a2_pulls_first20"] + rng.uniform(-.15, .15) for r in sel], c=col, s=12, label=lab, alpha=.8)
    ax.set_xlabel("Degraded visits in first 100 steps")
    ax.set_ylabel("A2 pulls in first 20 Degraded visits")
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/scatter_failure_features.png", dpi=200)
    good = [r["seed"] for r in rows if r["method"] == "B2_naive" and not r["failed_acc"]][0]
    bad0 = [r["seed"] for r in rows if r["method"] == "B2_naive" and r["failed_acc"]][0]
    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
    for ax, s, title in ((axs[0], good, f"healthy seed {good}"), (axs[1], bad0, f"failed seed {bad0}")):
        steps, _ = load("B2_naive", s)
        tt = [x["t"] for x in steps if "degraded" in x["agent_state"]]
        P = np.array([x["agent_state"]["degraded"] for x in steps if "degraded" in x["agent_state"]])
        for a in range(4):
            ax.plot(tt, P[:, a], label=f"A{a}", lw=1)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("step")
    axs[0].set_ylabel("p(Degraded, action)")
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/trace_degraded_policy.png", dpi=200)
    print("\nplots written:", os.listdir(OUT))
except ImportError:
    print("\nmatplotlib not importable, plots skipped")
