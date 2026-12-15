"""Exact game engine for Kuhn and Leduc poker.

Everything here is exact: expected values, best responses and CFR are computed
on the full game tree, so they serve as ground truth for the learned attackers.

Conventions
- Node kinds: 0 terminal, 1 chance, 2 player.
- payoff[] is always from player 0's point of view.
- A "profile" is an array (n_isets, 3) of action probabilities for every
  information set of both players; invalid actions have probability 0.
"""
import numpy as np


class Game:
    def __init__(self, name):
        self.name = name
        self.kind, self.player, self.iset, self.payoff, self.depth = [], [], [], [], []
        self.children, self.cprobs = [], []
        self.iset_index, self.iset_keys, self.iset_player, self.iset_nact = {}, [], [], []
        self.iset_actions = []

    # ---- building -------------------------------------------------------
    def _node(self, kind, depth, player=-1, iset=-1, payoff=0.0):
        self.kind.append(kind); self.player.append(player); self.iset.append(iset)
        self.payoff.append(payoff); self.depth.append(depth)
        self.children.append([]); self.cprobs.append([])
        return len(self.kind) - 1

    def terminal(self, depth, payoff):
        return self._node(0, depth, payoff=payoff)

    def chance(self, depth):
        return self._node(1, depth)

    def decision(self, depth, player, key, actions):
        if key not in self.iset_index:
            self.iset_index[key] = len(self.iset_keys)
            self.iset_keys.append(key); self.iset_player.append(player)
            self.iset_nact.append(len(actions)); self.iset_actions.append(actions)
        i = self.iset_index[key]
        assert self.iset_nact[i] == len(actions)
        return self._node(2, depth, player=player, iset=i)

    def finalize(self):
        self.N = len(self.kind)
        self.kind_a = np.array(self.kind); self.player_a = np.array(self.player)
        self.iset_a = np.array(self.iset); self.payoff_a = np.array(self.payoff, float)
        self.depth_a = np.array(self.depth)
        self.nI = len(self.iset_keys)
        self.iset_player_a = np.array(self.iset_player)
        self.nact_a = np.array(self.iset_nact)
        self.valid = np.zeros((self.nI, 3), bool)
        for i, n in enumerate(self.iset_nact):
            self.valid[i, :n] = True
        # edges
        ep, ec, ea, eprob = [], [], [], []
        for n in range(self.N):
            for a, c in enumerate(self.children[n]):
                ep.append(n); ec.append(c); ea.append(a)
                eprob.append(self.cprobs[n][a] if self.kind[n] == 1 else 0.0)
        ep, ec, ea, eprob = map(np.array, (ep, ec, ea, eprob))
        self.ep, self.ec, self.ea, self.eprob = ep, ec, ea, eprob
        self.e_is_chance = self.kind_a[ep] == 1
        self.e_iset = np.where(self.e_is_chance, 0, self.iset_a[ep])
        self.e_act = np.where(self.e_is_chance, 0, ea)
        self.e_player = self.player_a[ep]
        maxd = self.depth_a.max()
        self.levels = [np.where(self.depth_a[ep] == d)[0] for d in range(maxd + 1)]
        # every node of an information set sits at the same depth (needed by BR)
        idepth = {}
        for n in range(self.N):
            if self.kind[n] == 2:
                i = self.iset[n]
                assert idepth.setdefault(i, self.depth[n]) == self.depth[n]
        self.iset_depth = np.array([idepth[i] for i in range(self.nI)])
        # python-side copies for fast sampling
        self.py_children = self.children
        self.py_cum = [list(np.cumsum(p)) if p else [] for p in self.cprobs]
        return self

    # ---- exact evaluation ---------------------------------------------
    def edge_factor(self, profile):
        return np.where(self.e_is_chance, self.eprob, profile[self.e_iset, self.e_act])

    def values(self, profile):
        """Expected payoff (player 0) of every node under a full profile."""
        f = self.edge_factor(profile)
        V = np.where(self.kind_a == 0, self.payoff_a, 0.0)
        for lv in reversed(self.levels):
            np.add.at(V, self.ep[lv], f[lv] * V[self.ec[lv]])
        return V

    def ev(self, profile):
        return self.values(profile)[0]

    def reaches(self, profile):
        """Reach probabilities split by contributor: chance, player 0, player 1."""
        f = self.edge_factor(profile)
        rc = np.zeros(self.N); r0 = np.zeros(self.N); r1 = np.zeros(self.N)
        rc[0] = r0[0] = r1[0] = 1.0
        for lv in self.levels:
            p, c = self.ep[lv], self.ec[lv]
            ch = self.e_is_chance[lv]; pl = self.e_player[lv]
            rc[c] = rc[p] * np.where(ch, f[lv], 1.0)
            r0[c] = r0[p] * np.where(~ch & (pl == 0), f[lv], 1.0)
            r1[c] = r1[p] * np.where(~ch & (pl == 1), f[lv], 1.0)
        return rc, r0, r1

    def best_response(self, profile, seat, allowed=None):
        """Exact best response of `seat` against the other seat's part of `profile`.

        allowed: optional bool (nI,3) mask restricting the responder's actions.
        Returns (value for seat, deterministic BR action per iset of seat).
        """
        sign = 1.0 if seat == 0 else -1.0
        rc, r0, r1 = self.reaches(profile)
        ropp = rc * (r1 if seat == 0 else r0)
        f = self.edge_factor(profile)
        V = np.where(self.kind_a == 0, sign * self.payoff_a, 0.0)
        mask = self.valid.copy() if allowed is None else (self.valid & allowed)
        best = np.full(self.nI, -1)
        for lv in reversed(self.levels):
            p, c, a = self.ep[lv], self.ec[lv], self.ea[lv]
            mine = (~self.e_is_chance[lv]) & (self.e_player[lv] == seat)
            o = ~mine
            np.add.at(V, p[o], f[lv][o] * V[c[o]])
            if mine.any():
                pm, cm, am = p[mine], c[mine], a[mine]
                im = self.iset_a[pm]
                q = np.zeros((self.nI, 3))
                np.add.at(q, (im, am), ropp[pm] * V[cm])
                q = np.where(mask, q, -np.inf)
                touched = np.unique(im)
                best[touched] = np.argmax(q[touched], axis=1)
                take = am == best[im]
                V[pm[take]] = V[cm[take]]
        return V[0], best

    def exploitability(self, profile):
        b0, _ = self.best_response(profile, 0)
        b1, _ = self.best_response(profile, 1)
        return 0.5 * (b0 + b1)

    # ---- helpers -------------------------------------------------------
    def uniform(self):
        return self.valid / self.valid.sum(1, keepdims=True)

    def merge(self, seat_profile, other_profile, seat):
        """Profile taking `seat`'s isets from seat_profile and the rest from other."""
        m = (self.iset_player_a == seat)[:, None]
        return np.where(m, seat_profile, other_profile)

    def deterministic(self, best, base):
        """Turn a BR action vector into a profile (other isets copied from base)."""
        prof = base.copy()
        idx = np.where(best >= 0)[0]
        prof[idx] = 0.0
        prof[idx, best[idx]] = 1.0
        return prof

    def iset_reach(self, profile):
        """Total probability each information set is reached under profile."""
        rc, r0, r1 = self.reaches(profile)
        r = rc * r0 * r1
        out = np.zeros(self.nI)
        pn = np.where(self.kind_a == 2)[0]
        np.add.at(out, self.iset_a[pn], r[pn])
        return out


# ---------------------------------------------------------------------------
# CFR (vanilla or CFR+), simultaneous updates, returns average strategies
# ---------------------------------------------------------------------------
def regret_matching(g, R):
    pos = np.where(g.valid, np.maximum(R, 0.0), 0.0)
    s = pos.sum(1, keepdims=True)
    return np.where(s > 0, pos / np.where(s > 0, s, 1), g.uniform())


def cfr(g, iters, plus=False, snapshots=()):
    R = np.zeros((g.nI, 3)); S = np.zeros((g.nI, 3))
    snaps = {}
    pn = np.where(g.kind_a == 2)[0]
    player_e = ~g.e_is_chance
    for t in range(1, iters + 1):
        sig = regret_matching(g, R)
        rc, r0, r1 = g.reaches(sig)
        V = g.values(sig)
        # counterfactual regrets
        p, c, a = g.ep[player_e], g.ec[player_e], g.ea[player_e]
        pl = g.player_a[p]
        sign = np.where(pl == 0, 1.0, -1.0)
        cf = rc[p] * np.where(pl == 0, r1[p], r0[p])
        inst = np.zeros((g.nI, 3))
        np.add.at(inst, (g.iset_a[p], a), cf * sign * (V[c] - V[p]))
        R = R + inst
        if plus:
            R = np.maximum(R, 0.0)
        own = np.zeros(g.nI)
        own[g.iset_a[pn]] = np.where(g.player_a[pn] == 0, r0[pn], r1[pn])
        w = t if plus else 1.0
        S += w * own[:, None] * sig
        if t in snapshots:
            snaps[t] = average(g, S)
    return average(g, S), snaps


def average(g, S):
    s = S.sum(1, keepdims=True)
    return np.where(s > 0, S / np.where(s > 0, s, 1), g.uniform())


# ---------------------------------------------------------------------------
# Games
# ---------------------------------------------------------------------------
def kuhn():
    """Kuhn poker. Cards J=0,Q=1,K=2. Actions: 0 = pass (check/fold), 1 = bet/call."""
    g = Game("kuhn")
    root = g.chance(0)
    deals = [(a, b) for a in range(3) for b in range(3) if a != b]

    def build(c0, c1, h, d):
        win = 1 if c0 > c1 else -1
        term = {"pp": win, "bp": 1, "bb": 2 * win, "pbp": -1, "pbb": 2 * win}
        if h in term:
            return g.terminal(d, float(term[h]))
        pl = len(h) % 2
        card = c0 if pl == 0 else c1
        n = g.decision(d, pl, (pl, card, h), ["p", "b"])
        for act in "pb":
            g.children[n].append(build(c0, c1, h + act, d + 1))
        return n

    for c0, c1 in deals:
        g.children[root].append(build(c0, c1, "", 1))
        g.cprobs[root].append(1 / len(deals))
    return g.finalize()


def leduc():
    """Leduc hold'em (Southey et al. 2005). Deck J,J,Q,Q,K,K; ante 1;
    raise 2 in round 1 and 4 in round 2; at most 2 raises per round.
    Actions are labelled f (fold), c (check/call), r (raise)."""
    g = Game("leduc")
    root = g.chance(0)

    def showdown(r0, r1, b):
        if r0 == b and r1 != b:
            return 1
        if r1 == b and r0 != b:
            return -1
        return (r0 > r1) - (r0 < r1)

    def bet(cards, board, rnd, hist, rh, contrib, pl, raises, d):
        facing = contrib[pl] < contrib[1 - pl]
        acts = (["f"] if facing else []) + ["c"] + (["r"] if raises < 2 else [])
        r_me = cards[pl] // 2
        b = board // 2 if board is not None else -1
        n = g.decision(d, pl, (pl, r_me, b, hist + rh), acts)
        for act in acts:
            if act == "f":
                payoff = -contrib[0] if pl == 0 else contrib[1]
                child = g.terminal(d + 1, float(payoff))
            elif act == "c":
                newc = list(contrib)
                newc[pl] = contrib[1 - pl]
                if facing or rh.endswith("c"):            # round over
                    child = end_round(cards, board, rnd, hist + rh + "c", newc, d + 1)
                else:
                    child = bet(cards, board, rnd, hist, rh + "c", newc, 1 - pl, raises, d + 1)
            else:
                newc = list(contrib)
                newc[pl] = contrib[1 - pl] + (2 if rnd == 0 else 4)
                child = bet(cards, board, rnd, hist, rh + "r", newc, 1 - pl, raises + 1, d + 1)
            g.children[n].append(child)
        return n

    def end_round(cards, board, rnd, hist, contrib, d):
        if rnd == 1:
            s = showdown(cards[0] // 2, cards[1] // 2, board // 2)
            pay = contrib[1] if s > 0 else (-contrib[0] if s < 0 else 0)
            return g.terminal(d, float(pay))
        ch = g.chance(d)
        rest = [x for x in range(6) if x not in cards]
        for bc in rest:
            g.children[ch].append(bet(cards, bc, 1, hist + "/", "", contrib, 0, 0, d + 1))
            g.cprobs[ch].append(1 / len(rest))
        return ch

    deals = [(a, b) for a in range(6) for b in range(6) if a != b]
    for cards in deals:
        g.children[root].append(bet(cards, None, 0, "", "", [1, 1], 0, 0, 1))
        g.cprobs[root].append(1 / len(deals))
    return g.finalize()
