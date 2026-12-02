[![bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)][b]
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/asfel307/nonogram-solver-01-run-20261202/rank.svg)][b]
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/asfel307/nonogram-solver-01-run-20261202/reward.svg)][b]
[b]: https://make.fun/bounty/nonogram-solver-01-run-20261202

# Nonogram solver

A fast, deterministic nonogram solver in a single `main.ts` (Node 22, no
dependencies). It answers all 10 instances of a set in one run, well inside
the 60 second wall budget.

## How it works

- **Exact line solving** by forward/backward dynamic programming: for every
  row and column, all block placements consistent with the known cells are
  weighed, and every cell they all agree on is settled. Iterated to a fixed
  point over rows and columns.
- **Placement counting** per line (same DP, counting instead of deciding),
  which finds the most constrained line and the per-cell fill fractions.
- **Full probing** at shallow search depths: every unknown cell is tried
  both ways under propagation, ruling out values that contradict and keeping
  the cells both trials agree on.
- **Depth-first search** with an explicit stack (no JS recursion, the search
  can run thousands of decisions deep). It branches, in order, on whole-line
  placements while a line admits few of them, else on one block's start
  position (a coherent multi-cell decision), else on the most evenly split
  cell of the most constrained line. Most likely branch first, by fill
  fraction.
- **Deterministic**: fixed iteration orders, budgets counted in line solves
  and search nodes, never the clock and never randomness. Two runs on the
  same set write byte-identical outputs.
- **Safe fallback**: if a puzzle is not solved within its work budget, the
  solver still writes a format-valid grid (the partial line-solved grid,
  unknowns as `.`), so every instance stays answered.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

Reads `$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` for `i001`..`i010` and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty, one line
per row).

## Practice score

600,000 / 1,000,000 on the kit practice set (6/10 instances solved: all
puzzles up to 49x40, including the two 40-50 ones, in about 3 seconds
total). The four 60-70 puzzles are random dense instances where line
solving settles almost nothing and exact search needs far more than the
wall budget allows (over 200,000 search nodes without a solution on the
practice set); each consumes only its small capped budget (about 2.5 s)
and is answered with a partial grid. Total run about 13 s.

## License

MIT, see `LICENSE`.
