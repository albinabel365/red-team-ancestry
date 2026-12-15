# The Sparring Partner Who Knew Your Habits: code

How much of an AI's true weakness does a learned red team find, and does it matter
whether the red team "grew up" with the defender? Tested on Kuhn and Leduc poker,
where exploitability can be computed exactly.

```
experiment/
  games.py      exact engine: game trees, CFR / CFR+, best response, expected value
  attack.py     tabular REINFORCE red team (stranger / sibling / softened / confident starts)
  pilot.py      learning-rate pilot on random defenders (run before PROTOCOL.md)
  PROTOCOL.md   8 predictions, written before the main run
  sim.py        main run (~6 min, 10 processes) -> results/summary.json, runs.csv
  analyze.py    scores P1–P8 -> results/analysis.json
  explore.py    POST-HOC analyses -> results/explore.json, runs_confident.csv
  plots.py      result figures -> ../diagrams/d*.png
  explain.py    explanatory figures (rules, dials, regret, learning) -> ../diagrams/e*.png
diagrams/       d1–d9 (results) and e1–e7 (explanations) used in the article
```

Requirements: Python 3.10+, numpy, scipy, matplotlib. CPU only.

Article: "The Sparring Partner Who Knew Your Habits" (Medium).
