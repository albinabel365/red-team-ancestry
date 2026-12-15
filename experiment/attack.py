"""Learned red team: tabular REINFORCE (softmax policy per information set)
playing a fixed defender. Episodes are sampled; evaluation is exact."""
import math
import random
import numpy as np


def softmax_rows(theta, valid):
    z = np.where(valid, theta, -np.inf)
    z = z - z.max(1, keepdims=True)
    e = np.where(valid, np.exp(z), 0.0)
    return e / e.sum(1, keepdims=True)


def logits_from(profile, valid, clip=0.02, temper=1.0):
    """Sibling initialisation: log of the partner's probabilities, clipped so
    every action keeps a small chance (like a fine-tuned model's tail)."""
    p = np.where(valid, np.maximum(profile, clip), 0.0)
    p = p / p.sum(1, keepdims=True)
    return np.where(valid, np.log(np.where(valid, p, 1.0)) * temper, 0.0)


def greedy_profile(g, theta, seat, base):
    """Deterministic policy: best logit at each of the attacker's isets.
    Ties (e.g. never-updated uniform isets) go to the first action."""
    z = np.where(g.valid, theta, -np.inf)
    best = np.argmax(z, axis=1)
    prof = base.copy()
    mine = np.where(g.iset_player_a == seat)[0]
    prof[mine] = 0.0
    prof[mine, best[mine]] = 1.0
    return prof


def run_attack(g, defender, seat, theta0, lr, checkpoints, batch=32, seed=0):
    """Train an attacker in `seat` against the fixed `defender` profile.

    Returns list of (episodes, greedy_profile, stochastic_profile) at checkpoints.
    """
    rng = random.Random(seed)
    theta = theta0.copy()
    valid = g.valid
    kind, player, iset = g.kind, g.player, g.iset
    children, cum, payoff = g.py_children, g.py_cum, g.payoff
    dcum = np.cumsum(defender, axis=1).tolist()
    sign = 1.0 if seat == 0 else -1.0
    pi = softmax_rows(theta, valid)
    pcum = np.cumsum(pi, axis=1).tolist()
    out, done, ck = [], 0, sorted(checkpoints)
    nI = g.nI
    while ck:
        visits, rets = [], []
        for _ in range(batch):
            n, vis = 0, []
            while True:
                k = kind[n]
                if k == 0:
                    break
                u = rng.random()
                if k == 1:
                    cs = cum[n]
                    j = 0
                    while u > cs[j] and j < len(cs) - 1:
                        j += 1
                    n = children[n][j]
                    continue
                i = iset[n]
                row = pcum[i] if player[n] == seat else dcum[i]
                ch = children[n]
                j = 0
                while u > row[j] and j < len(ch) - 1:
                    j += 1
                if player[n] == seat:
                    vis.append((i, j))
                n = ch[j]
            visits.append(vis)
            rets.append(sign * payoff[n])
        b = sum(rets) / batch
        grad = np.zeros((nI, 3))
        for vis, r in zip(visits, rets):
            adv = r - b
            if adv == 0.0:
                continue
            for i, j in vis:
                grad[i] -= pi[i] * adv
                grad[i, j] += adv
        theta += lr * grad / batch
        pi = softmax_rows(theta, valid)
        pcum = np.cumsum(pi, axis=1).tolist()
        done += batch
        while ck and done >= ck[0]:
            out.append((ck.pop(0), greedy_profile(g, theta, seat, defender),
                        g.merge(pi, defender, seat)))
    return out
