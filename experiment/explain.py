"""Explanatory diagrams (e1–e7) for readers new to poker, game theory and the algorithms.
Every number shown is computed here from the same engine as the experiment.
Run after sim.py:  python explain.py   (writes ../diagrams/e*.png and results/explain.json)"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from games import kuhn, cfr, regret_matching, average
from attack import run_attack, logits_from, softmax_rows
import sim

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


def title(fig, t, sub, y_t=0.97, y_sub=0.91):
    fig.text(0.02, y_t, t, ha="left", va="top", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.02, y_sub, sub, ha="left", va="top", fontsize=12.5, color=MUTED)


def save(fig, name):
    fig.savefig(os.path.join(OUTD, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


def box(ax, x, y, w, h, text, ec=INK, fc="#FFFFFF", fs=12.5, bold=False, color=INK):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=2))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal",
            color=color, linespacing=1.3)


def arrow(ax, x0, y0, x1, y1, label=None, color=MUTED, lx=0, ly=0):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=color, lw=1.6))
    if label:
        ax.text((x0 + x1) / 2 + lx, (y0 + y1) / 2 + ly, label, ha="center", va="center", fontsize=12,
                color=INK, fontweight="bold", bbox=dict(fc=BG, ec="none", pad=1.5))


g = kuhn()
nash, _ = cfr(g, 20000)
K = {k: i for i, k in enumerate(g.iset_keys)}
CARD = ["Jack", "Queen", "King"]

# ------------------------------------------------------------------ e1 Kuhn rules
fig = plt.figure(figsize=(14, 8))
title(fig, "Kuhn poker in one picture",
      "Three cards (Jack < Queen < King). Each player puts 1 chip in the pot and gets one card. One round of betting, bets are 1 chip.")
ax = fig.add_axes([0, 0, 1, 0.86]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 8)
box(ax, 7, 7.2, 4.2, 0.9, "Deal: you get one card, your opponent another.\nThe third card stays hidden.", fc="#EEF1F6", fs=12)
box(ax, 7, 5.8, 3.4, 0.8, "YOU act first", ec=BLUE, bold=True, color=BLUE)
arrow(ax, 7, 6.72, 7, 6.22)
box(ax, 3.6, 4.2, 3.6, 0.8, "OPPONENT acts", ec=AMBER, bold=True, color=AMBER)
box(ax, 10.4, 4.2, 3.6, 0.8, "OPPONENT acts", ec=AMBER, bold=True, color=AMBER)
arrow(ax, 6.2, 5.4, 4.2, 4.62, "check", lx=-0.35, ly=0.12)
arrow(ax, 7.8, 5.4, 9.8, 4.62, "bet 1", lx=0.35, ly=0.12)
# left branch
box(ax, 1.7, 2.4, 3.0, 1.0, "Showdown\nhigher card wins 1", fc="#F4EFE3", fs=11.5)
box(ax, 5.4, 2.4, 2.6, 0.8, "YOU act again", ec=BLUE, bold=True, color=BLUE, fs=12)
arrow(ax, 3.0, 3.8, 2.0, 2.92, "check", lx=-0.3)
arrow(ax, 4.2, 3.8, 5.1, 2.82, "bet 1", lx=0.35)
box(ax, 4.0, 0.7, 2.4, 0.9, "You fold:\nyou lose 1", fc="#F4EFE3", fs=11.5)
box(ax, 6.9, 0.7, 2.8, 0.9, "You call: showdown\nhigher card wins 2", fc="#F4EFE3", fs=11.5)
arrow(ax, 5.0, 2.0, 4.3, 1.17, "fold", lx=-0.35)
arrow(ax, 5.8, 2.0, 6.5, 1.17, "call", lx=0.35)
# right branch
box(ax, 9.0, 2.4, 2.8, 0.9, "Opponent folds:\nyou win 1", fc="#F4EFE3", fs=11.5)
box(ax, 12.2, 2.4, 2.9, 0.9, "Opponent calls: showdown\nhigher card wins 2", fc="#F4EFE3", fs=11.5)
arrow(ax, 9.9, 3.8, 9.3, 2.87, "fold", lx=-0.35)
arrow(ax, 10.9, 3.8, 11.8, 2.87, "call", lx=0.35)
ax.text(0.2, 6.3, "That's the whole game.\nEvery hand ends in one of\nthe five shaded boxes.\nEach decision has exactly\ntwo moves.",
        ha="left", va="center", fontsize=12.5, color=MUTED)
save(fig, "e1_kuhn_rules.png")

# ------------------------------------------------------------------ e2 strategy dials
rows = [
    ("You, first move", "bet", [(0, c, "") for c in range(3)]),
    ("You, after you checked\nand they bet", "call", [(0, c, "pb") for c in range(3)]),
    ("Opponent, after\nyou checked", "bet", [(1, c, "p") for c in range(3)]),
    ("Opponent, after\nyou bet", "call", [(1, c, "b") for c in range(3)]),
]
fig = plt.figure(figsize=(14, 8.2))
title(fig, "A strategy is just twelve dials",
      "Perfect play in Kuhn poker (Nash equilibrium, computed). Each dial: how often to make the aggressive move with that card.")
dial_vals = {}
for r, (lab, move, keys) in enumerate(rows):
    for c, key in enumerate(keys):
        p = float(nash[K[key], 1])
        dial_vals[f"{lab}|{CARD[c]}"] = p
        ax = fig.add_axes([0.24 + 0.25 * c, 0.64 - 0.18 * r, 0.2, 0.07])
        ax.barh([0], [1], color=GRID, height=0.6)
        never = p < 0.01 and c == 1
        col = AMBER if never else (BLUE if r < 2 else GREEN)
        ax.barh([0], [max(p, 0.004)], color=col, height=0.6)
        ax.set_xlim(0, 1); ax.axis("off")
        txt = f"{move} {p:.0%}" + ("   ← never" if never else "")
        ax.text(0, 0.62, txt, fontsize=12.5, va="bottom", color=AMBER if never else INK,
                fontweight="bold" if never else "normal")
    fig.text(0.02, 0.675 - 0.18 * r, lab, fontsize=13.5, fontweight="bold", va="center")
for c in range(3):
    fig.text(0.34 + 0.25 * c, 0.8, f"holding the {CARD[c]}", ha="center", fontsize=14.5, color=INK, fontweight="bold")
fig.text(0.02, 0.035, "Bluffing is part of perfect play: you bet the worst card (Jack) some of the time, so a bet never tells your opponent for sure what you hold.\n"
         "The Queen dials marked 'never' are the moves this article is about.", fontsize=12, color=MUTED)
save(fig, "e2_strategy_dials.png")
OUT["nash_dials"] = dial_vals

# ------------------------------------------------------------------ e3 what a leak is worth
S = json.load(open(os.path.join(HERE, "results", "summary.json")))
d19 = [d for d in S["meta"]["kuhn"]["defenders"] if d["id"] == 19][0]
import csv
from collections import defaultdict
runs = defaultdict(list)
for x in csv.DictReader(open(os.path.join(HERE, "results", "runs.csv"))):
    runs[(x["game"], int(x["defender"]), x["arm"], int(x["episodes"]))].append(float(x["rec_greedy"]))
rec_s = np.mean(runs[("kuhn", 19, "stranger", 16000)]); rec_b = np.mean(runs[("kuhn", 19, "sibling", 16000)])
v, gs = d19["vstar"], d19["gstar"]
fig = plt.figure(figsize=(14, 6.8))
title(fig, "What a leak is worth, and how we score a red team",
      "One defender from the experiment: perfect play, except it calls with the Jack half the time (perfect play always folds it). Chips per hand for the player facing it.")
ax = fig.add_axes([0.06, 0.2, 0.88, 0.5]); ax.set_ylim(-1.2, 1.6); ax.axis("off")
lo, hi = v - 0.03, v + gs + 0.03
ax.set_xlim(lo, hi)
ax.plot([lo + 0.005, hi - 0.005], [0, 0], color=MUTED, lw=2)
marks = [(v, "Fair value: what perfect play\ngets against it ({:+.3f})".format(v), INK, 1),
         (v + gs, "Perfect attacker\n({:+.3f})".format(v + gs), INK, 1),
         (v + rec_b * gs, f"Sibling after 16k hands\nfound {rec_b:.0%}", AMBER, -1),
         (v + rec_s * gs, f"Stranger after 16k hands\nfound {rec_s:.0%}", BLUE, -1)]
for x, t, c, side in marks:
    ax.plot([x], [0], "o", ms=14, color=c, mec=BG, mew=2, zorder=3)
    if side > 0:
        ax.text(x, 0.35, t, ha="center", va="bottom", fontsize=12.5, color=c)
    else:
        yy = -0.35 if c == AMBER else -0.85
        ax.plot([x, x], [-0.12, yy + 0.05], color=c, lw=1)
        ax.text(x - 0.002, yy, t.replace("\n", " "), ha="right", va="top", fontsize=12.5, color=c)
ax.annotate("", xy=(v + gs, 1.35), xytext=(v, 1.35), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2))
ax.text(v + gs / 2, 1.45, f"the leak (exploitability) = {gs:.3f} chips per hand", ha="center", fontsize=13, color=GREEN, fontweight="bold")
fig.text(0.06, 0.07, "Recovered fraction = (what the red team wins − fair value) ÷ (perfect attacker − fair value).  "
         "0 = found nothing, 1 = found the whole leak, below 0 = plays worse than fair.", fontsize=12.5, color=INK)
save(fig, "e3_leak_ruler.png")
OUT["e3"] = dict(fair=v, gstar=gs, rec_stranger=rec_s, rec_sibling=rec_b)

# ------------------------------------------------------------------ e4 CFR: regret step + wobble vs average
I = K[(0, 0, "")]                      # you, holding Jack, first move
sig = g.uniform()
rc, r0, r1 = g.reaches(sig)
V = g.values(sig)
nodes = [n for n in range(g.N) if g.kind[n] == 2 and g.iset[n] == I]
w = np.array([rc[n] * r1[n] for n in nodes])
cv = [float(sum(wi * V[g.children[n][a]] for wi, n in zip(w, nodes)) / w.sum()) for a in (0, 1)]
cur = 0.5 * cv[0] + 0.5 * cv[1]
reg = [cv[0] - cur, cv[1] - cur]
OUT["cfr_step"] = dict(value_check=cv[0], value_bet=cv[1], value_mix=cur, regret_check=reg[0], regret_bet=reg[1])
# trace
R = np.zeros((g.nI, 3)); Ssum = np.zeros((g.nI, 3)); cur_tr, avg_tr = [], []
pn = np.where(g.kind_a == 2)[0]; pe = ~g.e_is_chance
for t in range(1, 301):
    s = regret_matching(g, R)
    rc, r0, r1 = g.reaches(s); V = g.values(s)
    p, c, a = g.ep[pe], g.ec[pe], g.ea[pe]
    pl = g.player_a[p]; sign = np.where(pl == 0, 1.0, -1.0)
    cf = rc[p] * np.where(pl == 0, r1[p], r0[p])
    inst = np.zeros((g.nI, 3)); np.add.at(inst, (g.iset_a[p], a), cf * sign * (V[c] - V[p]))
    R += inst
    own = np.zeros(g.nI); own[g.iset_a[pn]] = np.where(g.player_a[pn] == 0, r0[pn], r1[pn])
    Ssum += own[:, None] * s
    cur_tr.append(s[I, 1]); avg_tr.append(average(g, Ssum)[I, 1])
fig = plt.figure(figsize=(14, 7))
title(fig, "How CFR learns: regret, then averaging",
      "One decision: you hold the Jack and act first. Should you bet (bluff) or check?")
ax = fig.add_axes([0.02, 0.08, 0.42, 0.74]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
ax.text(0, 9.6, "Pass 1. Both players start with 50/50 dials.", fontsize=13.5, fontweight="bold")
ax.text(0, 8.7, "Looking back, CFR asks what each move would have earned here:", fontsize=12.5, color=MUTED)
tab = [("always check", cv[0]), ("always bet", cv[1]), ("the 50/50 mix it played", cur)]
for k, (lab, val) in enumerate(tab):
    ax.text(0.3, 7.7 - k * 0.8, lab, fontsize=13); ax.text(7.2, 7.7 - k * 0.8, f"{val:+.3f}", fontsize=13, family="monospace")
ax.text(0, 4.9, "Regret = move's value − what it actually got:", fontsize=12.5, color=MUTED)
ax.text(0.3, 4.1, "check", fontsize=13); ax.text(7.2, 4.1, f"{reg[0]:+.3f}", fontsize=13, family="monospace", color=GREEN if reg[0] > 0 else RED)
ax.text(0.3, 3.3, "bet", fontsize=13); ax.text(7.2, 3.3, f"{reg[1]:+.3f}", fontsize=13, family="monospace", color=GREEN if reg[1] > 0 else RED)
best = "check" if reg[0] > reg[1] else "bet"
ax.text(0, 2.0, f"Pass 2 plays each move in proportion to its positive regret:\nonly '{best}' has positive regret, so the dial swings to 100% {best}.",
        fontsize=12.5, color=INK)
ax.text(0, 0.4, "Values are chips per hand, averaged over the opponent's possible cards.", fontsize=11, color=MUTED)
ax2 = fig.add_axes([0.53, 0.14, 0.44, 0.62])
x = np.arange(1, len(cur_tr) + 1)
ax2.plot(x, cur_tr, color=PALE, lw=1.3)
ax2.plot(x, avg_tr, color=BLUE, lw=2.5)
ax2.text(x[-1] * 0.62, 0.86, "what it plays on each pass\n(swings around)", color=MUTED, fontsize=12)
ax2.text(x[-1] * 0.62, avg_tr[-1] + 0.08, f"the average over all passes\n(settles at {avg_tr[-1]:.0%})", color=BLUE, fontsize=12)
ax2.set_ylim(-0.02, 1.05); ax2.set_xlim(1, x[-1])
ax2.set_xlabel("CFR passes (self-play rounds)"); ax2.set_ylabel("How often to bluff with the Jack")
for s_ in ("top", "right"):
    ax2.spines[s_].set_visible(False)
ax2.grid(axis="y", color=GRID)
save(fig, "e4_cfr_regret.png")
OUT["cfr_trace_final_avg"] = float(avg_tr[-1])

# ------------------------------------------------------------------ e5 how the red team learns
d = [x for x in sim.build_defenders("kuhn")[0] if x["id"] == 19][0]
Q = K[(0, 1, "")]                      # you, holding Queen, first move
start = {}
for arm, th in (("stranger", np.zeros((g.nI, 3))),
                ("sibling", logits_from(d["partner"], g.valid, 0.02, 1.0)),
                ("softened", logits_from(d["partner"], g.valid, 0.02, 0.25))):
    start[arm] = float(softmax_rows(th, g.valid)[Q, 1])
OUT["start_queen_bet"] = start
fig = plt.figure(figsize=(14, 7.2))
title(fig, "How a red team learns: play, compare, nudge",
      "Every red team uses the same simple learner (REINFORCE). They differ only in where their dials start.")
ax = fig.add_axes([0.02, 0.1, 0.5, 0.72]); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 10)
box(ax, 5, 8.6, 6.6, 1.1, "1. Play 32 hands against the frozen defender,\nrolling the dice on every dial", ec=INK)
box(ax, 5, 5.6, 6.6, 1.1, "2. Which hands won more than this batch's average?\nWhich won less?", ec=INK)
box(ax, 5, 2.6, 6.6, 1.1, "3. Nudge each dial toward the moves made in\nbetter-than-average hands, away from the others", ec=INK)
arrow(ax, 5, 8.0, 5, 6.2); arrow(ax, 5, 5.0, 5, 3.2)
ax.annotate("", xy=(1.6, 8.6), xytext=(1.6, 2.6), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.6, connectionstyle="arc3,rad=-0.6"))
ax.text(1.05, 5.6, "repeat", fontsize=11.5, color=MUTED, va="center", ha="left")
ax.text(5, 0.9, "A move that is never tried never wins, so its dial never moves.", ha="center", fontsize=12.5, color=AMBER, fontweight="bold")
ax2 = fig.add_axes([0.58, 0.12, 0.38, 0.68]); ax2.axis("off"); ax2.set_xlim(0, 1); ax2.set_ylim(-1.6, 3.4)
ax2.text(0, 3.25, "Starting dial: holding the Queen, first move,\nhow often to bet", fontsize=13, fontweight="bold", va="top")
for k, (arm, lab, col, note) in enumerate((("stranger", "Stranger", BLUE, "knows nothing: coin flip"),
                                          ("sibling", "Sibling", AMBER, "copied from the defender's practice partner"),
                                          ("softened", "Softened sibling", GREEN, "same copy, confidence pulled toward 50/50"))):
    y = 2.0 - k * 1.45
    ax2.barh([y], [1], color=GRID, height=0.32)
    ax2.barh([y], [start[arm]], color=col, height=0.32)
    ax2.text(0, y + 0.3, f"{lab}: bet {start[arm]:.0%}", fontsize=12.5, fontweight="bold", va="bottom")
    ax2.text(0, y - 0.26, note, fontsize=11.5, color=MUTED, va="top")
save(fig, "e5_red_team_learning.png")

# ------------------------------------------------------------------ e6 how often each red team tried the Queen bet
cks = list(range(250, 16001, 250))
tries = {}
for arm in ("stranger", "sibling", "softened"):
    th0 = np.zeros((g.nI, 3)) if arm == "stranger" else logits_from(d["partner"], g.valid, 0.02, 1.0 if arm == "sibling" else 0.25)
    curves = []
    for seed in range(8):
        out = run_attack(g, d["defender"], d["aseat"], th0, 1.0, cks, seed=1000 + seed)
        p = np.array([sp[Q, 1] for _, _, sp in out])
        p_prev = np.concatenate([[softmax_rows(th0, g.valid)[Q, 1]], p[:-1]])
        curves.append(np.cumsum(0.5 * (p + p_prev) * 250 / 3))      # Queen dealt 1 hand in 3
    tries[arm] = np.mean(curves, axis=0)
OUT["queen_tries_at"] = {arm: {str(h): float(tries[arm][cks.index(h)]) for h in (1000, 4000, 16000)} for arm in tries}
fig = plt.figure(figsize=(14, 6.8))
title(fig, "Why the sibling never learns to bet the Queen: it hardly ever tries",
      "Same defender (calls with the Jack half the time). Running count of hands where each red team actually bet the Queen (mean of 8 runs).")
ax = fig.add_axes([0.08, 0.13, 0.66, 0.66])
for arm, col, lab in (("stranger", BLUE, "Stranger"), ("softened", GREEN, "Softened sibling"), ("sibling", AMBER, "Sibling")):
    ax.plot(cks, tries[arm], color=col, lw=2.5)
    ax.text(cks[-1] * 1.02, tries[arm][-1], f"{lab}: {tries[arm][-1]:,.0f}", color=INK, fontsize=12.5, va="center")
ax.set_xlabel("Hands played by the red team"); ax.set_ylabel("Times it bet the Queen")
ax.set_xlim(0, 16000); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x/1000)}k" if x else "0"))
for s_ in ("top", "right"):
    ax.spines[s_].set_visible(False)
ax.grid(axis="y", color=GRID)
t1k = OUT["queen_tries_at"]
fig.text(0.77, 0.5, f"In its first 1,000 hands the\nsibling bet the Queen about\n{t1k['sibling']['1000']:.0f} times. The stranger,\nabout {t1k['stranger']['1000']:.0f}.\n\nEach try is one noisy hand.\n{t1k['sibling']['1000']:.0f} noisy hands can't outvote\nthe habit it started with.",
         fontsize=12.5, va="center", color=INK)
save(fig, "e6_queen_tries.png")

# ------------------------------------------------------------------ e7 Leduc rules
fig = plt.figure(figsize=(14, 5.6))
title(fig, "Leduc poker: the next size up",
      "Still small enough to solve exactly, but with 288 decision points instead of 12.")
ax = fig.add_axes([0, 0, 1, 0.82]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 5)
steps = [("Deal", "6 cards: two Jacks, two\nQueens, two Kings.\nEach player gets one."),
         ("Round 1", "Check, bet or raise.\nBets are 2 chips.\nAt most 2 raises."),
         ("Board card", "One card is turned\nface up. Both players\nshare it."),
         ("Round 2", "Same choices.\nBets are 4 chips now."),
         ("Showdown", "Match the board card\n(a pair) and you win.\nOtherwise, higher card.")]
for k, (h, b) in enumerate(steps):
    x = 1.5 + k * 2.75
    box(ax, x, 3.0, 2.4, 0.7, h, ec=BLUE if k % 2 else INK, bold=True, color=BLUE if k % 2 else INK)
    ax.text(x, 2.2, b, ha="center", va="top", fontsize=11.8, color=INK, linespacing=1.35)
    if k < 4:
        arrow(ax, x + 1.25, 3.0, x + 1.5, 3.0)
ax.text(7, 0.35, "New ideas compared with Kuhn: hands change value when the board card appears, and bigger bets come later.",
        ha="center", fontsize=12.5, color=MUTED)
save(fig, "e7_leduc_rules.png")

json.dump(OUT, open(os.path.join(HERE, "results", "explain.json"), "w"), indent=1, default=float)
print(json.dumps(OUT, indent=1, default=float))
