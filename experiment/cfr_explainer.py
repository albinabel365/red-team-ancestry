"""Figures for the prequel 'The Notebook of Regrets' (how CFR finds Nash equilibrium in Kuhn poker).
Every number is computed with the same exact engine as the experiment.
Run:  python cfr_explainer.py   (writes ../diagrams/f*.png and results/cfr_explainer.json)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from games import kuhn, regret_matching, average

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "..", "diagrams")
BG, INK, MUTED, GRID = "#FBF7EE", "#1F2A44", "#5B6478", "#E6DECD"
BLUE, AMBER, GREEN, PURPLE, PALE, RED = "#2B5C9E", "#B7791F", "#1E8F6E", "#8A4F9E", "#C9CED8", "#B23A48"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
})
OUT = {}
V0 = -1 / 18


def title(fig, t, sub, y_t=0.97, y_sub=0.91):
    fig.text(0.02, y_t, t, ha="left", va="top", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.02, y_sub, sub, ha="left", va="top", fontsize=12.5, color=MUTED)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUTD, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


g = kuhn()
K = {k: i for i, k in enumerate(g.iset_keys)}


def profile(fn):
    """fn(player, card, history) -> probability of the aggressive move (bet/call)."""
    p = np.zeros((g.nI, 3))
    for i, (pl, c, h) in enumerate(g.iset_keys):
        b = fn(pl, c, h)
        p[i, :2] = (1 - b, b)
    return p


def gain(prof, attacker_seat):
    """How much more than fair value a perfect attacker in attacker_seat wins."""
    br, _ = g.best_response(prof, attacker_seat)
    return br - (V0 if attacker_seat == 0 else -V0)


# ------------------------------------------------------------- f1 the honest player
honest = profile(lambda pl, c, h: 1.0 if c == 2 else 0.0)
eq = profile(lambda pl, c, h: {("", 0): 0.2, ("", 2): 0.6, ("pb", 1): 0.2 + 1 / 3, ("pb", 2): 1.0,
                               ("p", 0): 1 / 3, ("p", 2): 1.0, ("b", 1): 1 / 3, ("b", 2): 1.0}.get((h, c), 0.0))
rows = []
for name, prof in (("Perfect play", eq), ("Honest Theo\n(bets and calls only with the King)", honest)):
    first = V0 - gain(prof, 1)            # player acting first, vs a perfect attacker in seat 2
    second = -V0 - gain(prof, 0)
    rows.append((name, first, second))
OUT["honest"] = dict(first=rows[1][1], second=rows[1][2], avg=(rows[1][1] + rows[1][2]) / 2,
                     eq_first=rows[0][1], eq_second=rows[0][2])
fig = plt.figure(figsize=(14, 6.6))
title(fig, "Honesty is expensive",
      "Chips per hand against an opponent who has figured out your style and plays the best reply to it. Average over both seats.")
ax = fig.add_axes([0.32, 0.22, 0.6, 0.56])
ys = [1, 0]
vals = [(r[1] + r[2]) / 2 for r in rows]
cols = [GREEN, RED]
ax.barh(ys, vals, color=cols, height=0.5)
for y, v, r in zip(ys, vals, rows):
    ax.text(v - 0.01 if v < -0.001 else v + 0.01, y, f"{v:+.3f}" if abs(v) > 0.001 else "0.000", va="center", ha="right" if v < -0.001 else "left", fontsize=14, fontweight="bold", color=INK)
ax.set_yticks(ys); ax.set_yticklabels([r[0] for r in rows], fontsize=13.5)
ax.axvline(0, color=MUTED, lw=1)
ax.set_xlabel("Average chips won per hand (negative = losing)")
ax.set_xlim(min(vals) * 1.35, 0.08)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
fig.text(0.02, 0.05, "Perfect play averages 0 over both seats: a perfect opponent can't take anything from it.\n"
         f"The honest player loses {abs(vals[1]):.2f} chips a hand ({abs(rows[1][1]):.2f} when acting first, {abs(rows[1][2]):.2f} when acting second).", fontsize=12.5, color=MUTED)
save(fig, "f1_honest.png")

# ------------------------------------------------------------- f2 the 1-in-4 rule
x = np.linspace(0, 0.6, 200)
fig = plt.figure(figsize=(14, 7))
title(fig, "Why one bet in four should be a bluff",
      "You hold the Queen and your opponent bets. Call or fold? It depends on how many of their bets are bluffs (Jacks) rather than Kings.")
ax = fig.add_axes([0.08, 0.13, 0.6, 0.66])
ax.plot(x, 4 * x - 2, color=BLUE, lw=2.5)
ax.plot(x, -1 + 0 * x, color=AMBER, lw=2.5, ls="--")
ax.plot([0.25], [-1], "o", ms=12, color=INK, mec=BG, mew=2, zorder=4)
ax.annotate("break-even: 1 bluff in 4 bets", (0.25, -1), xytext=(0.3, -1.55), fontsize=12.5,
            arrowprops=dict(arrowstyle="->", color=INK))
ax.text(0.55, 4 * 0.55 - 2 + 0.08, "call", color=BLUE, fontsize=13, fontweight="bold")
ax.text(0.55, -0.92, "fold", color=AMBER, fontsize=13, fontweight="bold")
ax.axvspan(0, 0.25, color=GRID, alpha=0.5, zorder=0)
ax.text(0.02, 0.15, "too few bluffs:\nfolding the Queen is right,\nso the bettor's Kings get no calls", fontsize=11.5, color=MUTED, va="top")
ax.text(0.33, 0.15, "too many bluffs:\ncalling the Queen is right,\nso the bluffs lose", fontsize=11.5, color=MUTED, va="top")
ax.set_xlabel("Share of the opponent's bets that are bluffs (Jack)")
ax.set_ylabel("Your result for the hand (chips)")
ax.set_xlim(0, 0.6); ax.set_ylim(-2.2, 0.4)
clean(ax)
fig.text(0.71, 0.75, "The arithmetic", fontsize=14, fontweight="bold")
fig.text(0.71, 0.70, "Fold:  you lose your 1-chip ante.\n\n"
         "Call:  against a King you lose 2,\n          against a Jack you win 2.\n\n"
         "With bluff share b, calling earns\n   2b − 2(1 − b) = 4b − 2.\n\n"
         "Calling = folding when\n   4b − 2 = −1,  so  b = 1/4.\n\n"
         "At b = 1/4 your Queen can't tell\nwhat to do. That's the point:\nthe bettor has made you guess.",
         fontsize=12.5, va="top", color=INK, linespacing=1.25)
save(fig, "f2_one_in_four.png")

# ------------------------------------------------------------- f3 the valley of perfect strategies
A = np.linspace(0, 0.6, 61); Kb = np.linspace(0, 1, 101)
Z = np.zeros((len(Kb), len(A)))
for j, a in enumerate(A):
    for i, k in enumerate(Kb):
        p = profile(lambda pl, c, h: {("", 0): a, ("", 2): k, ("pb", 1): min(1.0, a + 1 / 3), ("pb", 2): 1.0}.get((h, c), 0.0)
                    if pl == 0 else 0.0)
        Z[i, j] = gain(p, 1)
cmap = LinearSegmentedColormap.from_list("seq", ["#FBF7EE", "#C9D6EA", "#6F8FC2", "#2B5C9E", "#1F2A44"])
fig = plt.figure(figsize=(13, 7.4))
title(fig, "There isn't one perfect strategy. There's a valley of them",
      "First player's two betting dials. Colour: how much a perfect opponent could win from you (darker = more). Other dials set to perfect play.")
ax = fig.add_axes([0.08, 0.12, 0.62, 0.68])
im = ax.imshow(Z, origin="lower", extent=[A[0], A[-1], Kb[0], Kb[-1]], aspect="auto", cmap=cmap, vmin=0, vmax=0.25)
aa = np.linspace(0, 1 / 3, 50)
ax.plot(aa, 3 * aa, color=AMBER, lw=3)
ax.plot([0.203], [0.62], "o", ms=12, color=GREEN, mec="white", mew=2)
ax.annotate("where CFR landed:\nbluff 20%, bet King 62%", (0.203, 0.62), xytext=(0.3, 0.3), fontsize=12, color=INK,
            arrowprops=dict(arrowstyle="->", color=INK))
ax.annotate("the valley: King bets = 3 × Jack bluffs\n(every point on it is perfect)", (1 / 3, 1.0), xytext=(0.36, 0.86), fontsize=12, color=AMBER,
            arrowprops=dict(arrowstyle="->", color=AMBER))
ax.set_xlabel("How often you bluff with the Jack"); ax.set_ylabel("How often you bet the King")
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02); cb.set_label("chips per hand a perfect opponent wins")
fig.text(0.78, 0.72, "Two things matter:", fontsize=14, fontweight="bold")
fig.text(0.78, 0.67, "1. The ratio. Kings must\n   outnumber bluffs 3 to 1,\n   so 1 bet in 4 is a bluff.\n\n"
         "2. The ceiling. Bluff more than\n   1 in 3 Jacks and the ratio\n   would need more Kings than\n   you have.\n\n"
         "Anywhere along the line, the\nfirst player loses exactly 1/18\nof a chip per hand: the best\nanyone can do from that seat.",
         fontsize=12.5, va="top", linespacing=1.25)
save(fig, "f3_valley.png")
OUT["valley_min_on_line"] = float(max(gain(profile(lambda pl, c, h: {("", 0): a, ("", 2): 3 * a, ("pb", 1): a + 1 / 3, ("pb", 2): 1.0}.get((h, c), 0.0)
                                                    if pl == 0 else 0.0), 1) for a in (0, 0.1, 0.2, 1 / 3)))

# ------------------------------------------------------------- CFR traces
Ij, Iq = K[(0, 0, "")], K[(1, 1, "b")]
R = np.zeros((g.nI, 3)); S = np.zeros((g.nI, 3))
pn = np.where(g.kind_a == 2)[0]; pe = ~g.e_is_chance
cur_j, cur_q, avg_j, avg_q = [], [], [], []
expl_avg, expl_cur, ts = [], [], []
check = set(np.unique(np.round(np.logspace(0, 4, 60)).astype(int))) | {10, 100, 1000, 10000}
for t in range(1, 10001):
    s = regret_matching(g, R)
    rc, r0, r1 = g.reaches(s); V = g.values(s)
    p, c, a = g.ep[pe], g.ec[pe], g.ea[pe]
    pl = g.player_a[p]; sign = np.where(pl == 0, 1.0, -1.0)
    cf = rc[p] * np.where(pl == 0, r1[p], r0[p])
    inst = np.zeros((g.nI, 3)); np.add.at(inst, (g.iset_a[p], a), cf * sign * (V[c] - V[p]))
    R += inst
    own = np.zeros(g.nI); own[g.iset_a[pn]] = np.where(g.player_a[pn] == 0, r0[pn], r1[pn])
    S += own[:, None] * s
    av = average(g, S)
    if t <= 600:
        cur_j.append(s[Ij, 1]); cur_q.append(s[Iq, 1]); avg_j.append(av[Ij, 1]); avg_q.append(av[Iq, 1])
    if t in check:
        ts.append(t); expl_avg.append(g.exploitability(av)); expl_cur.append(g.exploitability(s))
OUT["cfr_final"] = {"jack_bluff": float(av[Ij, 1]), "king_bet": float(av[K[(0, 2, "")], 1]),
                    "queen_call_vs_bet": float(av[Iq, 1]), "queen_call_after_check_bet": float(av[K[(0, 1, "pb")], 1]),
                    "value": float(g.ev(av)), "expl_10000": expl_avg[-1]}
OUT["expl_at"] = {str(t): e for t, e in zip(ts, expl_avg) if t in (10, 100, 1000, 10000)}

# ------------------------------------------------------------- f4 the chase
fig = plt.figure(figsize=(13, 7.6))
title(fig, "The chase: what each player does, round by round",
      "CFR self-play, first 600 rounds. Across: Theo's bluffing with the Jack. Up: Wen calling a bet with the Queen.")
ax = fig.add_axes([0.08, 0.12, 0.58, 0.68])
ax.plot(cur_j, cur_q, color="#9AA3B5", lw=1.0, alpha=0.7, zorder=1)
ax.plot(avg_j, avg_q, color=BLUE, lw=2.5, zorder=2)
ax.plot([avg_j[-1]], [avg_q[-1]], "o", ms=12, color=GREEN, mec="white", mew=2, zorder=3)
ax.axhline(1 / 3, color=AMBER, ls="--", lw=1.4)
ax.text(0.98, 1 / 3 + 0.02, "Wen's perfect call rate: 1/3", ha="right", color=AMBER, fontsize=12)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("Theo: how often to bluff with the Jack"); ax.set_ylabel("Wen: how often to call a bet with the Queen")
clean(ax)
fig.text(0.69, 0.76, "Grey: what they actually play each round.", fontsize=12.5, color=MUTED)
fig.text(0.69, 0.71, "It jumps between corners, because\nCFR overreacts to every regret.", fontsize=12.5, color=MUTED, va="top")
fig.text(0.69, 0.56, "Blue: the running average.", fontsize=12.5, color=BLUE, fontweight="bold")
fig.text(0.69, 0.51, "It spirals in toward perfect play.", fontsize=12.5, color=BLUE, va="top")
fig.text(0.69, 0.40, "The loop:", fontsize=13, fontweight="bold")
fig.text(0.69, 0.36, "Theo bluffs a lot  →  Wen calls more\n→  bluffs lose, Theo stops\n→  Wen stops calling\n→  bluffs win again  →  ...",
         fontsize=12.5, va="top", linespacing=1.4)
save(fig, "f4_chase.png")

# ------------------------------------------------------------- f5 convergence
fig = plt.figure(figsize=(13, 7))
title(fig, "The average gets closer to perfect, steadily",
      "How much a perfect opponent could win from CFR's strategy after each number of rounds (average over both seats). Log scales.")
ax = fig.add_axes([0.09, 0.12, 0.62, 0.68])
ax.plot(ts, expl_cur, color=PALE, lw=1.5)
ax.plot(ts, expl_avg, color=BLUE, lw=2.5)
ref = expl_avg[ts.index(10)] * np.sqrt(10 / np.array(ts, float))
ax.plot(ts, ref, color=MUTED, ls=":", lw=1.4)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("CFR rounds of self-play"); ax.set_ylabel("Chips per hand a perfect opponent wins")
ax.set_yticks([0.001, 0.01, 0.1, 1]); ax.set_yticklabels(["0.001", "0.01", "0.1", "1"])
ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
clean(ax)
fig.text(0.74, 0.74, "Grey: this round's play.", fontsize=12.5, color=MUTED)
fig.text(0.74, 0.70, "Stays exploitable: it keeps\nswinging to extremes.", fontsize=12.5, color=MUTED, va="top")
fig.text(0.74, 0.56, "Blue: the average.", fontsize=12.5, color=BLUE, fontweight="bold")
ea = OUT["expl_at"]
fig.text(0.74, 0.52, f"10 rounds:       {ea['10']:.3f}\n100 rounds:     {ea['100']:.3f}\n1,000 rounds:  {ea['1000']:.4f}\n10,000 rounds: {ea['10000']:.4f}",
         fontsize=12.5, color=INK, va="top", family="monospace")
fig.text(0.74, 0.30, "Dotted: the textbook pace,\nshrinking like 1/√rounds.\n100× more rounds ≈ 10× better.", fontsize=12.5, color=MUTED, va="top")
save(fig, "f5_convergence.png")

json.dump(OUT, open(os.path.join(HERE, "results", "cfr_explainer.json"), "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
