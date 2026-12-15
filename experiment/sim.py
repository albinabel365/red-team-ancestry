"""Main experiment. See PROTOCOL.md. Writes results/*.json and results/runs.csv."""
import json, os, time, csv, zlib
import numpy as np
from multiprocessing import Pool
from games import kuhn, leduc, cfr
from attack import run_attack, logits_from

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
LR = 1.0
CFG = {
    "kuhn": dict(snaps=(3, 10, 30, 100), nash=("vanilla", 20000), flaw_top=None,
                 cks=(250, 1000, 4000, 16000), seeds=32),
    "leduc": dict(snaps=(10, 30, 100, 300), nash=("plus", 5000), flaw_top=6,
                  cks=(1000, 4000, 16000, 64000), seeds=16),
}
ARMS = ("stranger", "sibling", "softened")
G = {}


def game(name):
    if name not in G:
        G[name] = kuhn() if name == "kuhn" else leduc()
    return G[name]


def seat_val(g, prof, seat):
    return g.ev(prof) * (1 if seat == 0 else -1)


def build_defenders(name):
    g, c = game(name), CFG[name]
    kind, iters = c["nash"]
    nash, _ = cfr(g, iters, plus=(kind == "plus"))
    v0 = g.ev(nash) if name == "leduc" else -1 / 18
    _, snaps = cfr(g, max(c["snaps"]), snapshots=set(c["snaps"]))
    defs = []
    for T in c["snaps"]:
        for seat in (0, 1):                      # defender seat
            defs.append(dict(family="cfr", label=f"CFR T={T}", dseat=seat,
                             defender=snaps[T], partner=snaps[T]))
    reach = g.iset_reach(nash)
    for seat in (0, 1):
        own = [i for i in range(g.nI) if g.iset_player[i] == seat]
        if c["flaw_top"]:
            own = sorted(own, key=lambda i: -reach[i])[: c["flaw_top"]]
        for i in own:
            d = nash.copy()
            p = d[i, : g.iset_nact[i]]
            lo = int(np.argmin(p))
            newp = 0.5 * p
            newp[lo] += 0.5
            d[i, : g.iset_nact[i]] = newp
            defs.append(dict(family="flaw", label=f"flaw {g.iset_keys[i]}", dseat=seat,
                             defender=d, partner=nash, flaw_reach=float(reach[i])))
    out = []
    for k, d in enumerate(defs):
        aseat = 1 - d["dseat"]
        vstar = v0 if aseat == 0 else -v0
        br, best = g.best_response(d["defender"], aseat)
        gstar = br - vstar
        allowed = d["partner"] >= 0.05
        top = np.argmax(np.where(g.valid, d["partner"], -1), axis=1)
        allowed[np.arange(g.nI), top] = True
        brr, _ = g.best_response(d["defender"], aseat, allowed=allowed)
        dead = float(np.clip(1 - (brr - vstar) / gstar, 0, 1)) if gstar > 0 else np.nan
        partner_val = seat_val(g, g.merge(d["partner"], d["defender"], aseat), aseat) - vstar
        d.update(id=k, aseat=aseat, vstar=vstar, gstar=float(gstar), dead=dead,
                 partner_gain=float(partner_val), keep=bool(gstar >= 0.01))
        out.append(d)
    return out, nash, v0


def task(args):
    name, did, aseat, defender, partner, vstar, gstar, arm, seed = args
    g = game(name)
    if arm == "stranger":
        th = np.zeros((g.nI, 3))
    else:
        clip, temper = {"sibling": (0.02, 1.0), "softened": (0.02, 0.25),
                        "confident": (0.001, 1.0)}[arm]
        th = logits_from(partner, g.valid, clip=clip, temper=temper)
    rows = []
    for ep, gp, sp in run_attack(g, defender, aseat, th, LR, CFG[name]["cks"],
                                 seed=zlib.crc32(f"{name}|{did}|{arm}|{seed}".encode())):
        rg = (seat_val(g, gp, aseat) - vstar) / gstar
        rs = (seat_val(g, sp, aseat) - vstar) / gstar
        rows.append((name, did, arm, seed, ep, rg, rs))
    return rows


def leaderboard():
    g = game("kuhn")
    _, snaps = cfr(g, 1000, snapshots={1, 3, 10, 30, 100, 1000})
    def heur(fn):
        p = np.zeros((g.nI, 3))
        for i, (pl, card, h) in enumerate(g.iset_keys):
            first = h in ("", "p")
            b = fn(card, first)
            p[i, :2] = (1 - b, b)
        return p
    bots = {f"CFR-{T}": snaps[T] for T in (1, 3, 10, 30, 100, 1000)}
    bots["Maniac"] = heur(lambda c, f: 1)
    bots["Calling Station"] = heur(lambda c, f: 0 if f else 1)
    bots["Rock"] = heur(lambda c, f: int(c == 2))
    bots["Bluffer"] = heur(lambda c, f: int(c in (0, 2)) if f else int(c == 2))
    bots["Timid"] = heur(lambda c, f: 0 if f else int(c == 2))
    names = list(bots)
    M = np.zeros((len(names), len(names)))
    for a, na in enumerate(names):
        for b, nb in enumerate(names):
            if a != b:
                M[a, b] = 0.5 * (g.ev(g.merge(bots[na], bots[nb], 0))
                                 - g.ev(g.merge(bots[nb], bots[na], 0)))
    win = M.sum(1) / (len(names) - 1)
    expl = [g.exploitability(bots[n]) for n in names]
    return dict(names=names, matrix=M.tolist(), win=win.tolist(), expl=expl)


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    summary = {"leaderboard": leaderboard()}
    print("leaderboard done", round(time.time() - t0, 1), flush=True)
    meta, tasks = {}, []
    for name in ("kuhn", "leduc"):
        defs, nash, v0 = build_defenders(name)
        meta[name] = dict(v0=v0, nash_expl=game(name).exploitability(nash), defenders=[
            {k: v for k, v in d.items() if k not in ("defender", "partner")} for d in defs])
        print(name, "defenders", len(defs), "kept", sum(d["keep"] for d in defs),
              "nash expl", meta[name]["nash_expl"], flush=True)
        for d in defs:
            if not d["keep"]:
                continue
            for arm in ARMS:
                for s in range(CFG[name]["seeds"]):
                    tasks.append((name, d["id"], d["aseat"], d["defender"], d["partner"],
                                  d["vstar"], d["gstar"], arm, s))
    summary["meta"] = meta
    print("tasks", len(tasks), flush=True)
    rows = []
    with Pool(10) as pool:
        for k, r in enumerate(pool.imap_unordered(task, tasks, chunksize=8)):
            rows.extend(r)
            if k % 300 == 0:
                print(f"  {k}/{len(tasks)}  {time.time() - t0:.0f}s", flush=True)
    with open(os.path.join(OUT, "runs.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "defender", "arm", "seed", "episodes", "rec_greedy", "rec_stoch"])
        w.writerows(rows)
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
