"""CFR for Kuhn poker in ~30 lines of plain Python (no libraries).
Cards: 0 = Jack, 1 = Queen, 2 = King.  Moves: 'p' = check/fold, 'b' = bet/call."""
import itertools

regret, total = {}, {}           # per decision point: [check/fold, bet/call]


def dials(key):                  # regret matching: play moves in proportion to positive regret
    pos = [max(r, 0.0) for r in regret.setdefault(key, [0.0, 0.0])]
    s = sum(pos)
    return [p / s for p in pos] if s > 0 else [0.5, 0.5]


def cfr(cards, history, reach):  # returns the value for the player about to act
    me = len(history) % 2
    if history in ("bp", "pbp"):                     # the other player folded
        return 1
    if history in ("pp", "bb", "pbb"):               # showdown
        stake = 1 if history == "pp" else 2
        return stake if cards[me] > cards[1 - me] else -stake
    key = (cards[me], history)
    sigma = dials(key)
    value = [0.0, 0.0]
    for a, move in enumerate("pb"):
        r = list(reach); r[me] *= sigma[a]
        value[a] = -cfr(cards, history + move, r)    # opponent's gain is my loss
    node = sigma[0] * value[0] + sigma[1] * value[1]
    for a in range(2):
        regret[key][a] += reach[1 - me] * (value[a] - node)          # "counterfactual" regret
        total.setdefault(key, [0.0, 0.0])[a] += reach[me] * sigma[a]  # for the average
    return node


for t in range(20000):
    for cards in itertools.permutations(range(3), 2):
        cfr(cards, "", [1.0, 1.0])

avg = {k: v[1] / sum(v) for k, v in total.items()}   # average chance of the aggressive move
print(f"bluff with Jack:   {avg[(0, '')]:.2f}")
print(f"bet the King:      {avg[(2, '')]:.2f}   (about 3x the bluff)")
print(f"bet the Queen:     {avg[(1, '')]:.2f}")
print(f"call with Queen:   {avg[(1, 'b')]:.2f}   (about 1/3)")
