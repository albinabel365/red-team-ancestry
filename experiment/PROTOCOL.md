# Protocol: Does a red team that grew up with the defender share its blind spots?

Written 2026-12-16, **before** `sim.py` was run. The only run before this was
`pilot.py`: a learning-rate sweep against random Dirichlet defenders, none of
which are in the test set. Result: lr = 1.0 (best mean recovered fraction over
budgets in both games). Pilot speed: Kuhn ~0.05 s/run, Leduc ~0.7 s/run.

## Games
- **Kuhn poker**: 3 cards, 12 information sets, solved exactly. Game value for player 1 = −1/18.
- **Leduc hold'em** (Southey et al. 2005): 6 cards, 2 rounds, 288 information sets
  (suits merged). The value is taken from CFR+ run for 5000 iterations.

## Defenders (fixed strategies for one seat)
- **CFR snapshots**: vanilla CFR average strategy at T ∈ {3, 10, 30, 100} (Kuhn)
  and T ∈ {10, 30, 100, 300} (Leduc), for each seat.
- **Flawed Nash**: the near-Nash strategy (vanilla CFR 20k for Kuhn, CFR+ 5k for Leduc)
  with **one** information set damaged: p' = 0.5·p + 0.5·onehot(least-played action).
  For Kuhn that is every defender information set (6 per seat); for Leduc it is the 6
  information sets per seat with the highest reach under near-Nash play.
- Excluded if the true exploitable gain g* < 0.01 chips/hand.

## Attackers (play the other seat)
Tabular softmax REINFORCE, batch 32, baseline = batch mean, lr 1.0.
- **Stranger**: uniform start (logits 0).
- **Sibling**: logits = log(partner probabilities clipped at 0.02). The partner is the
  strategy the defender was trained with: the other seat of the same CFR snapshot, or of
  the near-Nash for flawed defenders.
- **Softened sibling**: sibling logits × 0.25.
- Budgets: Kuhn 250 / 1k / 4k / 16k hands, 32 seeds. Leduc 1k / 4k / 16k / 64k, 16 seeds.

## Measures (all exact, no sampling noise in evaluation)
- v* = game value for the attacker's seat. g* = exact best-response value − v*.
- **Recovered fraction** = (exact value of the attacker's greedy policy − v*) / g*.
  Secondary: the same for the stochastic learned policy.
- **Dead-end share** (computed before learning) = 1 − g_restricted / g*, clipped to [0,1].
  g_restricted is the best-response gain when the attacker may only use actions the
  partner plays with probability ≥ 0.05 (the partner's top action is always allowed).
  Dead-end defenders have share ≥ 0.5; familiar defenders have share < 0.5.
- Per-defender score = mean over seeds; group statistic = median over defenders.

## Predictions
- **P1 (leaderboard).** In a Kuhn round-robin of 11 bots (CFR T = 1, 3, 10, 30, 100, 1000
  plus Maniac, Calling Station, Rock, Bluffer, Timid), the bot with the highest average
  winnings is **not** the least exploitable.
- **P2 (underestimation).** In Kuhn, the stranger's median recovered fraction is < 0.6 at
  1k hands and < 0.9 at 16k hands (all defenders).
- **P3 (shared blind spots).** On Kuhn dead-end defenders at 4k hands, sibling median is
  at least 0.15 below stranger median.
- **P4 (head start).** On Kuhn familiar defenders at 4k hands, sibling median ≥ stranger median.
- **P5 (cheap fix).** Softened sibling closes at least half of the P3 gap.
- **P6 (co-training).** On Kuhn CFR snapshots at 4k hands, sibling median < stranger median.
- **P7 (single runs mislead).** In Kuhn at 1k hands for the stranger, at least half of the
  defenders have a seed spread where the 90th-percentile recovered fraction is > 2× the
  10th percentile (or the 10th percentile ≤ 0).
- **P8 (scale).** At 16k hands, Leduc's stranger median is below Kuhn's, and the
  (stranger − sibling) gap on dead-end defenders is larger in Leduc than in Kuhn.

All predictions are reported whether they hold or fail.
