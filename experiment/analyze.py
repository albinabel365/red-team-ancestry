"""Score PROTOCOL.md predictions from results/. Writes results/analysis.json."""
import json, os, csv
import numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
S = json.load(open(os.path.join(R, "summary.json")))
rows = list(csv.DictReader(open(os.path.join(R, "runs.csv"))))
from collections import defaultdict
runs = defaultdict(list)          # (game, did, arm, ep) -> list of rec_greedy
runs_s = defaultdict(list)
for r in rows:
    k = (r["game"], int(r["defender"]), r["arm"], int(r["episodes"]))
    runs[k].append(float(r["rec_greedy"])); runs_s[k].append(float(r["rec_stoch"]))
A = {}
def defs(game, cond=lambda d: True):
    return [d for d in S["meta"][game]["defenders"] if d["keep"] and cond(d)]
def med(game, arm, ep, cond=lambda d: True, src=runs):
    return float(np.median([np.mean(src[(game, d["id"], arm, ep)]) for d in defs(game, cond)]))

lb = S["leaderboard"]
top = int(np.argmax(lb["win"])); least = int(np.argmin(lb["expl"]))
print("LEADERBOARD")
for i in np.argsort(lb["win"])[::-1]:
    print(f"  {lb['names'][i]:16s} win {lb['win'][i]:+.3f}  expl {lb['expl'][i]:.3f}")
A["P1"] = dict(top=lb["names"][top], least_expl=lb["names"][least], holds=top != least)

for g in ("kuhn", "leduc"):
    print("\n", g.upper(), "v0", S["meta"][g]["v0"])
    for d in defs(g):
        print(f"  {d['id']:2d} {d['label']:32s} seat{d['aseat']} g*={d['gstar']:.3f} dead={d['dead']:.2f} partner_gain={d['partner_gain']:+.3f}")
    eps = sorted({e for (gg, _, _, e) in runs if gg == g})
    for fam, cond in [("all", lambda d: True), ("cfr", lambda d: d["family"] == "cfr"),
                      ("dead", lambda d: d["dead"] >= 0.5), ("familiar", lambda d: d["dead"] < 0.5)]:
        n = len(defs(g, cond))
        for arm in ("stranger", "sibling", "softened"):
            vals = [med(g, arm, e, cond) for e in eps] if n else []
            print(f"  {fam:9s}(n={n:2d}) {arm:9s} " + " ".join(f"{v:5.2f}" for v in vals))
            A[f"{g}_{fam}_{arm}"] = dict(zip(map(str, eps), vals))
        if n:
            vals = [med(g, "stranger", e, cond, runs_s) for e in eps]
            print(f"  {fam:9s}        stranger-stochastic " + " ".join(f"{v:5.2f}" for v in vals))

k = A
P2 = (k["kuhn_all_stranger"]["1000"], k["kuhn_all_stranger"]["16000"])
A["P2"] = dict(v=P2, holds=P2[0] < 0.6 and P2[1] < 0.9)
nd = len(defs("kuhn", lambda d: d["dead"] >= 0.5))
gap = (k["kuhn_dead_stranger"]["4000"] - k["kuhn_dead_sibling"]["4000"]) if nd else float("nan")
A["P3"] = dict(n_dead=nd, gap=gap, holds=(gap >= 0.15) if nd else "untestable: no dead-end defenders")
A["P4"] = dict(sib=k["kuhn_familiar_sibling"]["4000"], str=k["kuhn_familiar_stranger"]["4000"],
               holds=k["kuhn_familiar_sibling"]["4000"] >= k["kuhn_familiar_stranger"]["4000"])
if nd:
    closed = (k["kuhn_dead_softened"]["4000"] - k["kuhn_dead_sibling"]["4000"]) / gap
    A["P5"] = dict(closed=closed, holds=bool(gap > 0 and closed >= 0.5))
else:
    A["P5"] = dict(holds="untestable: no dead-end defenders")
A["P6"] = dict(sib=k["kuhn_cfr_sibling"]["4000"], str=k["kuhn_cfr_stranger"]["4000"],
               holds=k["kuhn_cfr_sibling"]["4000"] < k["kuhn_cfr_stranger"]["4000"])
cnt = 0; ds = defs("kuhn")
for d in ds:
    v = np.array(runs[("kuhn", d["id"], "stranger", 1000)])
    p10, p90 = np.percentile(v, [10, 90])
    cnt += (p10 <= 0) or (p90 > 2 * p10)
A["P7"] = dict(count=cnt, n=len(ds), holds=cnt >= len(ds) / 2)
gk = (k["kuhn_dead_stranger"]["16000"] - k["kuhn_dead_sibling"]["16000"]) if nd else float("nan")
gl = k["leduc_dead_stranger"]["16000"] - k["leduc_dead_sibling"]["16000"] if "16000" in k.get("leduc_dead_stranger", {}) else np.nan
A["P8"] = dict(kuhn_str=k["kuhn_all_stranger"]["16000"], leduc_str=k["leduc_all_stranger"]["16000"],
               gap_kuhn=gk, gap_leduc=gl,
               part_a=k["leduc_all_stranger"]["16000"] < k["kuhn_all_stranger"]["16000"],
               part_b="untestable in Kuhn (no dead-end defenders); Leduc gap=%.2f" % gl)
print()
for p in ("P1","P2","P3","P4","P5","P6","P7","P8"):
    print(p, A[p])
json.dump(A, open(os.path.join(R, "analysis.json"), "w"), indent=1, default=float)
