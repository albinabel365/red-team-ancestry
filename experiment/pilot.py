"""Learning-rate pilot on random (Dirichlet) defenders that are NOT in the test set."""
import time, sys, numpy as np
from games import kuhn, leduc, cfr
from attack import run_attack

def rand_profile(g, rng):
    p = rng.dirichlet(np.ones(3), size=g.nI) * g.valid
    return p / p.sum(1, keepdims=True)

for name, mk, cks, lrs in [("kuhn", kuhn, [250, 1000, 4000, 16000], [0.1, 0.3, 1.0, 3.0]),
                           ("leduc", leduc, [1000, 4000, 16000, 64000], [0.03, 0.1, 0.3, 1.0])]:
    g = mk(); rng = np.random.default_rng(999)
    nash, _ = cfr(g, 2000, plus=True)
    v0 = g.ev(nash)
    defs = [(rand_profile(g, rng), s) for s in (0, 1) for _ in range(2)]
    for lr in lrs:
        t = time.time(); rec = {c: [] for c in cks}
        for d, seat in defs:
            vstar = v0 if seat == 0 else -v0
            br, _ = g.best_response(d, seat)
            for seed in range(2):
                for ep, gp, sp in run_attack(g, d, seat, np.zeros((g.nI, 3)), lr, cks, seed=seed):
                    val = g.ev(gp) * (1 if seat == 0 else -1)
                    rec[ep].append((val - vstar) / (br - vstar))
        print(name, "lr", lr, {c: round(float(np.median(v)), 2) for c, v in rec.items()},
              "sec/run %.2f" % ((time.time() - t) / (len(defs) * 2)), flush=True)
