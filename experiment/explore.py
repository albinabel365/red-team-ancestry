"""POST-HOC exploratory analyses (not in PROTOCOL.md; decided after seeing results).
E1  rank correlation between dead-end share and the sibling's deficit
E2  'confident sibling': partner probabilities clipped at 0.001 instead of 0.02
E3  two-team ensemble: per seed, the better of stranger and sibling
E4  greedy vs stochastic (training-average) estimates
"""
import csv, json, os, time
import numpy as np
from multiprocessing import Pool
from scipy.stats import spearmanr
import sim
from collections import defaultdict

R = sim.OUT

def main():
    S = json.load(open(os.path.join(R, "summary.json")))
    tasks = []
    for name in ("kuhn", "leduc"):
        defs, _, _ = sim.build_defenders(name)
        for d in defs:
            for s in range(sim.CFG[name]["seeds"]):
                tasks.append((name, d["id"], d["aseat"], d["defender"], d["partner"],
                              d["vstar"], d["gstar"], "confident", s))
    t0 = time.time()
    rows = []
    with Pool(10) as pool:
        for r in pool.imap_unordered(sim.task, tasks, chunksize=8):
            rows.extend(r)
    print("confident runs", len(tasks), round(time.time() - t0), "s")
    with open(os.path.join(R, "runs_confident.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["game", "defender", "arm", "seed", "episodes", "rec_greedy", "rec_stoch"]); w.writerows(rows)

    runs = defaultdict(dict); stoch = defaultdict(dict)
    for fn in ("runs.csv", "runs_confident.csv"):
        for x in csv.DictReader(open(os.path.join(R, fn))):
            k = (x["game"], int(x["defender"]), x["arm"], int(x["episodes"]))
            runs[k][int(x["seed"])] = float(x["rec_greedy"]); stoch[k][int(x["seed"])] = float(x["rec_stoch"])
    E = {}
    for g in ("kuhn", "leduc"):
        ds = S["meta"][g]["defenders"]; eps = sim.CFG[g]["cks"]
        mid = eps[2]
        dead = [d["dead"] for d in ds]
        deficit = [np.mean(list(runs[(g, d["id"], "stranger", mid)].values())) -
                   np.mean(list(runs[(g, d["id"], "sibling", mid)].values())) for d in ds]
        rho, p = spearmanr(dead, deficit)
        E[f"{g}_E1"] = dict(budget=mid, rho=rho, p=p)
        tab = {}
        for arm in ("stranger", "sibling", "softened", "confident", "ensemble"):
            tab[arm] = []
            for e in eps:
                per = []
                for d in ds:
                    if arm == "ensemble":
                        a, b = runs[(g, d["id"], "stranger", e)], runs[(g, d["id"], "sibling", e)]
                        per.append(np.mean([max(a[s], b[s]) for s in a]))
                    else:
                        per.append(np.mean(list(runs[(g, d["id"], arm, e)].values())))
                tab[arm].append(float(np.median(per)))
        # plateau defenders: worst per-defender sibling score at the top budget
        top = eps[-1]
        worst = sorted(ds, key=lambda d: np.mean(list(runs[(g, d["id"], "sibling", top)].values())))[:4]
        E[f"{g}_table"] = dict(budgets=eps, **tab)
        E[f"{g}_worst_sibling"] = [dict(id=d["id"], label=d["label"], dead=d["dead"],
            **{arm: float(np.mean(list(runs[(g, d["id"], arm, top)].values())))
               for arm in ("stranger", "sibling", "confident", "softened")}) for d in worst]
        E[f"{g}_stoch_stranger"] = [float(np.median([np.mean(list(stoch[(g, d["id"], "stranger", e)].values())) for d in ds])) for e in eps]
        E[f"{g}_stoch_sibling"] = [float(np.median([np.mean(list(stoch[(g, d["id"], "sibling", e)].values())) for d in ds])) for e in eps]
    json.dump(E, open(os.path.join(R, "explore.json"), "w"), indent=1, default=float)
    print(json.dumps(E, indent=1, default=float))

if __name__ == "__main__":
    main()
