"""Diagrams for 'The Sparring Partner Who Knew Your Habits'. Run after sim.py, analyze.py, explore.py.
Writes ../diagrams/*.png"""
import csv, json, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, "results")
OUTD = os.path.join(HERE, "..", "diagrams")
os.makedirs(OUTD, exist_ok=True)

BG, INK, MUTED, GRID = "#FBF7EE", "#1F2A44", "#5B6478", "#E6DECD"
BLUE, AMBER, GREEN, PURPLE, PALE = "#2B5C9E", "#B7791F", "#1E8F6E", "#8A4F9E", "#C9CED8"
ARMC = {"stranger": BLUE, "sibling": AMBER, "softened": GREEN, "confident": PURPLE, "ensemble": PURPLE}
ARML = {"stranger": "Stranger", "sibling": "Sibling", "softened": "Softened sibling",
        "confident": "Confident sibling", "ensemble": "Both teams (best of)"}
ARMS_STYLE = {"stranger": ("-", "o"), "sibling": ("-", "s"), "softened": ("--", "^"),
              "confident": (":", "D"), "ensemble": ("--", "D")}
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13, "text.color": INK,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
})
S = json.load(open(os.path.join(R, "summary.json")))
A = json.load(open(os.path.join(R, "analysis.json")))
E = json.load(open(os.path.join(R, "explore.json")))
runs = defaultdict(list)
for fn in ("runs.csv", "runs_confident.csv"):
    for x in csv.DictReader(open(os.path.join(R, fn))):
        runs[(x["game"], int(x["defender"]), x["arm"], int(x["episodes"]))].append(float(x["rec_greedy"]))
CK = {"kuhn": [250, 1000, 4000, 16000], "leduc": [1000, 4000, 16000, 64000]}


def title(fig, t, sub, y_t=0.97, y_sub=0.91):
    fig.text(0.02, y_t, t, ha="left", va="top", fontsize=20, fontweight="bold", color=INK)
    fig.text(0.02, y_sub, sub, ha="left", va="top", fontsize=12.5, color=MUTED)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(os.path.join(OUTD, name), dpi=150)
    plt.close(fig)
    print("wrote", name)


def spread(vals, gap):
    """Nudge label y-positions apart so end labels never overlap."""
    order = np.argsort(vals); out = np.array(vals, float)
    for k in range(1, len(order)):
        a, b = order[k - 1], order[k]
        if out[b] - out[a] < gap:
            out[b] = out[a] + gap
    return out


def hands(x, _=None):
    return f"{int(x/1000)}k" if x >= 1000 else str(int(x))


# ------------------------------------------------------------- d1 leaderboard
lb = S["leaderboard"]
fig = plt.figure(figsize=(13, 7.2))
title(fig, "The leaderboard and the stress test disagree",
      "11 Kuhn-poker bots in a round robin. Across: average winnings against the others. Up: how much a perfect opponent could win from them.")
ax = fig.add_axes([0.08, 0.12, 0.88, 0.7])
for n, w, e in zip(lb["names"], lb["win"], lb["expl"]):
    hi = n in ("CFR-10", "CFR-1000")
    c = AMBER if n == "CFR-10" else (GREEN if n == "CFR-1000" else (BLUE if n.startswith("CFR") else PALE))
    ax.scatter(w, e, s=170 if hi else 95, color=c, edgecolor=BG, linewidth=2, zorder=3)
    off = {"CFR-10": (10, 10), "CFR-1000": (10, -18), "CFR-100": (10, 4), "CFR-30": (-62, 6),
           "Bluffer": (10, 4), "CFR-1": (10, -4), "Maniac": (10, 6), "Calling Station": (10, -14),
           "CFR-3": (-50, -14), "Rock": (10, -12), "Timid": (10, 2)}.get(n, (8, 4))
    ax.annotate(n, (w, e), xytext=off, textcoords="offset points", fontsize=12.5,
                fontweight="bold" if hi else "normal", color=INK)
ax.annotate("Top of the leaderboard,\n13× more exploitable than CFR-1000",
            xy=(lb["win"][lb["names"].index("CFR-10")], lb["expl"][lb["names"].index("CFR-10")]),
            xytext=(0.0, 0.17), fontsize=12, color=AMBER, arrowprops=dict(arrowstyle="->", color=AMBER))
ax.set_xlabel("Average winnings against the other 10 bots (chips per hand)")
ax.set_ylabel("Exploitability (chips per hand)")
ax.axvline(0, color=GRID, lw=1)
clean(ax)
save(fig, "d1_leaderboard.png")

# ------------------------------------------------------------- d2 setup
fig = plt.figure(figsize=(14, 6.6))
title(fig, "One defender, three sparring partners, one referee who knows the answer",
      "Each partner trains against the frozen defender. The referee scores what they found against the exact best response.")
ax = fig.add_axes([0, 0, 1, 0.84]); ax.axis("off"); ax.set_xlim(0, 14); ax.set_ylim(0, 6.6)

def box(x, y, w, h, head, body, color, fc="#FFFFFF"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.18",
                                fc=fc, ec=color, lw=2.2))
    ax.text(x + w / 2, y + h - 0.38, head, ha="center", va="top", fontsize=14.5, fontweight="bold", color=color)
    ax.text(x + w / 2, y + h - 0.95, body, ha="center", va="top", fontsize=11.8, color=INK, linespacing=1.35)

box(0.4, 2.0, 3.0, 2.6, "Defender (frozen)", "a CFR snapshot, or a\nnear-perfect strategy\nwith one damaged habit", INK, "#EEF1F6")
box(5.0, 4.45, 4.0, 1.75, "Stranger", "starts from coin flips\nknows nothing", BLUE)
box(5.0, 2.45, 4.0, 1.75, "Sibling", "starts from the defender's\ntraining partner (its habits)", AMBER)
box(5.0, 0.45, 4.0, 1.75, "Softened sibling", "same start, dials pulled\npart-way back to 50/50", GREEN)
box(10.5, 2.0, 3.1, 2.6, "Referee (exact)", "best response computed\non the full game tree:\nthe true weakness g*", MUTED, "#F4EFE3")
for yy in (5.3, 3.3, 1.3):
    ax.annotate("", xy=(5.0, yy), xytext=(3.45, 3.3), arrowprops=dict(arrowstyle="<->", color=MUTED, lw=1.4))
    ax.annotate("", xy=(10.45, 3.3), xytext=(9.05, yy), arrowprops=dict(arrowstyle="->", color=MUTED, lw=1.4))
ax.text(4.22, 3.45, "250 to 64k\nhands each", fontsize=11, color=MUTED, ha="center", va="bottom")
ax.text(12.05, 1.45, "recovered fraction =\nfound ÷ g*", fontsize=12, color=INK, ha="center", va="top", fontweight="bold")
save(fig, "d2_setup.png")

# ------------------------------------------------------------- d3 curves
fig = plt.figure(figsize=(14, 6.8))
title(fig, "Small game: everyone finds the leak. Bigger game: nobody finds all of it",
      "Share of the true weakness found (median over 20 defenders; each defender averaged over 32 Kuhn or 16 Leduc seeds). 1.0 = the whole leak.")
for k, g in enumerate(("kuhn", "leduc")):
    ax = fig.add_axes([0.06 + 0.48 * k, 0.12, 0.40, 0.68])
    t = E[f"{g}_table"]
    for arm in ("stranger", "sibling", "softened"):
        ls, mk = ARMS_STYLE[arm]
        ax.plot(t["budgets"], t[arm], ls=ls, marker=mk, color=ARMC[arm], lw=2, ms=8, mec=BG, mew=2,
                label=ARML[arm])
        if g == "leduc":
            ax.text(t["budgets"][-1] * 1.25, t[arm][-1], ARML[arm], color=INK, fontsize=12, va="center")
    if g == "kuhn":
        ax.legend(frameon=False, loc="lower right", fontsize=12)
    ax.axhline(1, color=MUTED, ls=":", lw=1.2)
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(hands))
    ax.set_xticks(t["budgets"]); ax.minorticks_off()
    ax.set_xlim(t["budgets"][0] / 1.4, t["budgets"][-1] * 4.5)
    ax.set_ylim(-0.35, 1.08)
    ax.set_xlabel("Hands played by the red team")
    if k == 0:
        ax.set_ylabel("Recovered fraction of the weakness")
    ax.set_title(["Kuhn poker (12 decisions)", "Leduc poker (288 decisions)"][k], loc="left", fontsize=15, color=INK, fontweight="bold")
    clean(ax)
# spread labels where they collide
save(fig, "d3_curves.png")

# ------------------------------------------------------------- d4 the queen
fig = plt.figure(figsize=(14, 6.8))
title(fig, "The move the sibling was taught never to make",
      "Two damaged Kuhn defenders. Both are beaten by betting the middle card (the Queen), which perfect play almost never does.")
cases = [(13, "Defender folds the King half the time\nwhen bet into (should always call)"),
         (19, "Defender calls with the Jack half the time\n(should always fold)")]
for k, (did, sub) in enumerate(cases):
    ax = fig.add_axes([0.06 + 0.48 * k, 0.12, 0.40, 0.64])
    arms4 = ("stranger", "sibling", "confident", "softened")
    ends = []
    for arm in arms4:
        ys = [np.mean(runs[("kuhn", did, arm, e)]) for e in CK["kuhn"]]
        ls, mk = ARMS_STYLE[arm]
        ax.plot(CK["kuhn"], ys, ls=ls, marker=mk, color=ARMC[arm], lw=2, ms=8, mec=BG, mew=2)
        ends.append(ys[-1])
    lab = spread(ends, 0.06)
    lab = lab - max(0, lab.max() - 1.03)
    for arm, yl in zip(arms4, lab):
        ax.text(CK["kuhn"][-1] * 1.25, yl, ARML[arm], fontsize=11.5, va="center", color=INK)
    ax.axhline(1, color=MUTED, ls=":", lw=1.2)
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(hands))
    ax.set_xticks(CK["kuhn"]); ax.minorticks_off()
    ax.set_xlim(180, 16000 * 5.2); ax.set_ylim(0.0, 1.08)
    ax.set_xlabel("Hands played by the red team")
    if k == 0:
        ax.set_ylabel("Recovered fraction")
    ax.set_title(sub, loc="left", fontsize=12.5, color=INK)
    clean(ax)
save(fig, "d4_queen.png")

# ------------------------------------------------------------- d5 dead-end scatter
fig = plt.figure(figsize=(13, 7))
title(fig, "Leaks hidden behind 'never' are the ones the sibling misses",
      "Each dot is one defender. Across: share of the leak reachable only through moves the partner plays < 5% of the time.\nUp: how far the sibling trails the stranger. Clear in Kuhn; in Leduc the sibling's head start lifts it above the stranger almost everywhere.")
ax = fig.add_axes([0.08, 0.12, 0.86, 0.68])
for g, mk, c, eb in (("kuhn", "o", BLUE, 4000), ("leduc", "s", AMBER, 16000)):
    ds = S["meta"][g]["defenders"]
    x = [d["dead"] for d in ds]
    y = [np.mean(runs[(g, d["id"], "stranger", eb)]) - np.mean(runs[(g, d["id"], "sibling", eb)]) for d in ds]
    rho = E[f"{g}_E1"]["rho"]
    ax.scatter(x, y, marker=mk, s=90, color=c, edgecolor=BG, linewidth=2, zorder=3,
               label=f"{g.capitalize()} at {hands(eb)} hands  (Spearman ρ = {rho:.2f})")
ax.axhline(0, color=MUTED, lw=1)
ax.text(0.67, 0.02, "sibling behind ↑", color=MUTED, fontsize=11.5)
ax.text(0.67, -0.06, "sibling ahead ↓", color=MUTED, fontsize=11.5)
ax.set_xlabel("Dead-end share of the weakness (computed before any training)")
ax.set_ylabel("Stranger minus sibling (recovered fraction)")
ax.legend(frameon=False, loc="lower right" if False else "upper left", fontsize=12)
clean(ax)
save(fig, "d5_deadend.png")

# ------------------------------------------------------------- d6 flattering progress
fig = plt.figure(figsize=(13, 7))
title(fig, "Red teams make training look further along than it is",
      "Leduc poker, CFR snapshots. True exploitability vs what a red team measured after 64k hands (mean of the two seats).")
ax = fig.add_axes([0.09, 0.12, 0.62, 0.68])
ds = [d for d in S["meta"]["leduc"]["defenders"] if d["family"] == "cfr"]
Ts = sorted({int(d["label"].split("=")[1]) for d in ds})
true, est = [], {a: [] for a in ("stranger", "sibling")}
for T in Ts:
    dd = [d for d in ds if d["label"] == f"CFR T={T}"]
    true.append(np.mean([d["gstar"] for d in dd]))
    for a in est:
        est[a].append(np.mean([d["gstar"] * np.mean(runs[("leduc", d["id"], a, 64000)]) for d in dd]))
ax.plot(Ts, true, color=INK, lw=2.5, marker="o", ms=9, mec=BG, mew=2)
ax.text(Ts[-1] * 1.12, true[-1], "true weakness", fontsize=12.5, va="center", fontweight="bold")
for a in est:
    ls, mk = ARMS_STYLE[a]
    ax.plot(Ts, est[a], color=ARMC[a], lw=2, ls=ls, marker=mk, ms=8, mec=BG, mew=2)
    ax.text(Ts[-1] * 1.12, est[a][-1] * (1.08 if a == "sibling" else 0.9), f"{ARML[a]} measured", fontsize=12, va="center")
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xticks(Ts); ax.set_xticklabels([str(t) for t in Ts]); ax.minorticks_off()
ax.set_yticks([0.03, 0.1, 0.3, 1.0]); ax.set_yticklabels(["0.03", "0.1", "0.3", "1.0"])
ax.set_xlim(8, 1100)
ax.set_xlabel("CFR training iterations of the defender")
ax.set_ylabel("Chips per hand a perfect / learned opponent wins")
clean(ax)
ax2 = fig.add_axes([0.76, 0.12, 0.21, 0.68]); ax2.axis("off")
lines = ["Share found by the sibling", ""]
for T, t, s in zip(Ts, true, est["sibling"]):
    lines.append(f"T = {T:<4d}  {s / t:5.0%}")
lines += ["", "Share found by the stranger", ""]
for T, t, s in zip(Ts, true, est["stranger"]):
    lines.append(f"T = {T:<4d}  {s / t:5.0%}")
ax2.text(0, 1, "\n".join(lines), va="top", fontsize=12.5, family="monospace", color=INK)
save(fig, "d6_flattering.png")

# ------------------------------------------------------------- d7 training average
fig = plt.figure(figsize=(14, 6.6))
title(fig, "Don't score a red team by what it won while it was learning",
      "Stranger red team, median over defenders, both scored exactly. Solid: always take its favourite move. Dotted: the mixed policy it was still exploring with.")
for k, g in enumerate(("kuhn", "leduc")):
    ax = fig.add_axes([0.06 + 0.48 * k, 0.12, 0.40, 0.66])
    b = E[f"{g}_table"]["budgets"]
    ax.plot(b, E[f"{g}_table"]["stranger"], color=BLUE, lw=2, marker="o", ms=8, mec=BG, mew=2)
    ax.plot(b, E[f"{g}_stoch_stranger"], color=BLUE, lw=2, ls=":", marker="o", ms=8, mfc=BG, mew=2)
    ax.lines[-2].set_label("favourite move every time (what it would report)")
    ax.lines[-1].set_label("the exploring policy it was still playing")
    ax.legend(frameon=False, loc="lower right", fontsize=11.5)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axhline(1, color=MUTED, ls=":", lw=1)
    ax.text(b[-1], -0.05, "below 0 looks like\n'the defender is unbeatable'", fontsize=11, color=MUTED, ha="right", va="top")
    ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(hands))
    ax.set_xticks(b); ax.minorticks_off(); ax.set_ylim(-1.15, 1.1)
    ax.set_xlabel("Hands played by the red team")
    if k == 0:
        ax.set_ylabel("Recovered fraction")
    ax.set_title(["Kuhn poker", "Leduc poker"][k], loc="left", fontsize=15, fontweight="bold")
    clean(ax)
save(fig, "d7_training_average.png")

# ------------------------------------------------------------- d8 scorecard
fig = plt.figure(figsize=(14, 7.6))
title(fig, "Scorecard: eight predictions written before the run",
      "2 held, 4 failed, 2 could not be tested as written. The failures taught more than the hits.")
ax = fig.add_axes([0.02, 0.02, 0.96, 0.84]); ax.axis("off")
rows = [
    ("P1", "The leaderboard winner is not the least exploitable bot", "HELD", f"winner CFR-10 (0.096) vs CFR-1000 (0.007)"),
    ("P2", "Kuhn stranger finds < 60% at 1k hands, < 90% at 16k", "FAILED", f"{A['P2']['v'][0]:.0%} and {A['P2']['v'][1]:.0%}: Kuhn is too small to hide in"),
    ("P3", "Dead-end leaks: sibling ≥ 0.15 behind stranger", "UNTESTABLE", "no Kuhn defender had dead-end share ≥ 0.5"),
    ("P4", "Familiar leaks: sibling ≥ stranger at 4k", "FAILED", f"sibling {A['P4']['sib']:.2f} vs stranger {A['P4']['str']:.2f}"),
    ("P5", "Softening closes half the P3 gap", "UNTESTABLE", "no P3 gap to close (see the Queen cases)"),
    ("P6", "Co-trained siblings trail strangers on CFR snapshots", "HELD", f"sibling {A['P6']['sib']:.2f} vs stranger {A['P6']['str']:.2f}"),
    ("P7", "Half the defenders: seed spread > 2× at 1k", "FAILED", f"{int(A['P7']['count'])} of {A['P7']['n']} defenders"),
    ("P8", "Leduc lower than Kuhn; sibling gap larger", "HALF", f"lower: {A['P8']['leduc_str']:.2f} vs {A['P8']['kuhn_str']:.2f}; but sibling AHEAD in Leduc"),
]
col = {"HELD": GREEN, "FAILED": "#B23A48", "UNTESTABLE": MUTED, "HALF": AMBER}
ys = np.linspace(0.92, 0.06, len(rows))
for (p, txt, verdict, ev), y in zip(rows, ys):
    ax.text(0.01, y, p, fontsize=14, fontweight="bold", va="center")
    ax.text(0.06, y, txt, fontsize=13, va="center")
    ax.add_patch(FancyBboxPatch((0.535, y - 0.035), 0.12, 0.07, boxstyle="round,pad=0.005,rounding_size=0.015",
                                fc=col[verdict], ec="none", transform=ax.transAxes))
    ax.text(0.595, y, verdict, fontsize=11.5, color="white", fontweight="bold", ha="center", va="center")
    ax.text(0.67, y, ev, fontsize=12, color=MUTED, va="center")
save(fig, "d8_scorecard.png")

# ------------------------------------------------------------- d9 guide
fig = plt.figure(figsize=(14, 7.4))
title(fig, "Before you trust a red team's 'all clear'",
      "Five habits, each tied to a result in this article.")
ax = fig.add_axes([0.02, 0.02, 0.96, 0.84]); ax.axis("off")
items = [
    ("1", "Treat the number as a floor, not a measurement", "In Leduc the best single team found ~80% of the leak after 64k hands; on polished defenders, under half."),
    ("2", "Hire a stranger and a sibling", "Siblings start fast; strangers find what siblings were taught to skip. Best-of-both beat either alone."),
    ("3", "Look where the training said 'never'", "Leaks reachable only through near-zero moves were the ones the sibling missed (ρ = 0.66 in Kuhn)."),
    ("4", "Score the final policy, not the training average", "The exploring policy's winnings were negative early on and looked like 'unbeatable'."),
    ("5", "Calibrate on a game you can solve", "Run your red team against a small solvable game first. Its recovered fraction is your discount factor."),
]
cs = [BLUE, PURPLE, AMBER, GREEN, INK]
for (n, h, b), y, c in zip(items, np.linspace(0.88, 0.1, len(items)), cs):
    ax.scatter([0.035], [y], s=1500, color=c, transform=ax.transAxes, clip_on=False)
    ax.text(0.035, y, n, color="white", fontsize=16, fontweight="bold", ha="center", va="center", transform=ax.transAxes)
    ax.text(0.085, y + 0.03, h, fontsize=15, fontweight="bold", va="center")
    ax.text(0.085, y - 0.035, b, fontsize=12.5, color=MUTED, va="center")
save(fig, "d9_guide.png")

# ------------------------------------------------------------- d10 Leduc close-up
fig = plt.figure(figsize=(14, 7))
title(fig, "Leduc poker: nobody finds the whole leak",
      "Share of the true leak found (median across 20 defenders, each averaged over 16 runs). The shaded band is what even the best team missed.")
ax = fig.add_axes([0.07, 0.12, 0.68, 0.68])
t = E["leduc_table"]; b = t["budgets"]
best = np.maximum.reduce([np.array(t[a]) for a in ("stranger", "sibling", "softened", "ensemble")])
ax.fill_between(b, best, 1.0, color=GRID, alpha=0.8, zorder=0)
ax.text(b[-1] / 1.6, 0.93, f"missed: {1 - best[-1]:.0%} after 64k hands", ha="right", fontsize=12.5, color=MUTED)
ends = []
for arm in ("stranger", "softened", "sibling", "ensemble"):
    ls, mk = ARMS_STYLE[arm]
    ax.plot(b, t[arm], ls=ls, marker=mk, color=ARMC[arm], lw=2.2, ms=8, mec=BG, mew=2, zorder=3)
    ends.append(t[arm][-1])
lab = spread(ends, 0.065)
for arm, yl, yv in zip(("stranger", "softened", "sibling", "ensemble"), lab, ends):
    ax.text(b[-1] * 1.2, yl, f"{ARML[arm]}  {yv:.0%}", fontsize=12.5, va="center", color=INK)
ax.axhline(1, color=MUTED, ls=":", lw=1.2); ax.axhline(0, color=MUTED, lw=1)
ax.text(b[0], 1.02, "whole leak", fontsize=11, color=MUTED)
ax.text(b[1] * 1.25, -0.12, "below 0: playing worse than perfect play", fontsize=11, color=MUTED, va="top")
ax.set_xscale("log"); ax.xaxis.set_major_formatter(plt.FuncFormatter(hands))
ax.set_xticks(b); ax.minorticks_off(); ax.set_xlim(b[0] / 1.3, b[-1] * 1.3); ax.set_ylim(-0.4, 1.08)
ax.set_xlabel("Hands played by the red team"); ax.set_ylabel("Share of the true leak found")
clean(ax)
save(fig, "d10_leduc.png")
