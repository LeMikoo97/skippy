---
name: hillclimb
description: Run a sustained single-metric improvement campaign with a fixed baseline, one hypothesis per round, a decision log, and one commit per verified win. Use when a measurable target will take several rounds.
license: MIT
metadata:
  author: Lauren Tan
  upstream: https://github.com/cursor/plugins/tree/main/pstack
  port-author: Michael Denyer
  port: https://github.com/michael-denyer/pstack-claude
---

# Hillclimb

Measure each change against the previous round under the same conditions.
Keep verified improvements and revert losing experiments.

## The loop

1. **Fix the baseline.** Record the metric and which direction is better, the
   target, any experiment budget, and the constraints that must hold. Choose
   a representative workload, record the environment, and run one repeatable
   measurement command enough times to see its normal variation. Record the
   starting value and run the relevant regression checks. Restart the climb
   if the measurement command or workload must change.
2. **Keep a decision log.** In the Git directory reported by
   `git rev-parse --absolute-git-dir`, create `hillclimb/<task-slug>.tsv`.
   Record the baseline and target, then append one row per round with the
   hypothesis, change, before and after values, evidence, and verdict.
3. **Test one hypothesis per round.** Write the expected effect before
   editing. Run the frozen measurement command before and after the change
   on the experiment branch, then rerun the regression checks.
4. **Decide.** Keep a change only when the gain exceeds normal variation and
   the checks pass. Commit each verified win on its own, staging only the
   round's changes. Discard only the round's changes for losses or
   inconclusive results, and record what you learned.
5. **Repeat** until the target is reached, the agreed budget runs out, or
   worthwhile hypotheses are exhausted. Keep the original baseline for the
   cumulative comparison and use the last kept result as the starting point
   for the next round.

## Report

Give the original and final measured values, the delta, rounds run, wins
kept, and what was tried and rejected. Include the decision log path and
distinguish measured results from inferences.
