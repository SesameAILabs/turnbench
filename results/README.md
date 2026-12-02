# Results

Final scored artifacts, regenerated whenever baselines' committed
predictions or operating points change.

- `leaderboard-test.json`: the official test leaderboard. Every baseline's
  committed `predictions-test.json` is scored against the held-out gold.
  Regenerate it in two steps, in this order:

  ```
  uv run python turnbench/analysis/leaderboard.py \
      --dataset mundo-ai/turn-benchmark-test-golden \
      --json results/leaderboard-test.json
  uv run python turnbench/analysis/results_by_conversation_type.py \
      --dataset mundo-ai/turn-benchmark-test-golden \
      --json results/leaderboard-test.json
  ```

  The second step merges the per-conversation-type breakdown (`by_type`,
  `types`) into the same file. The leaderboard site serves a copy of this
  file; re-sync it after regenerating.
- `leaderboard-v2-test.json`: the v2 test leaderboard (`docs/V2.md`) over every
  baseline with dev and test probabilities, scored at the hidden test decision
  points:

  ```
  uv run python -m turnbench.v2.leaderboard --json results/leaderboard-v2-test.json
  ```

  The leaderboard site serves a copy of this file too.
- `v2-dev-decision-points.json`: every v2 decision point on dev (task, speaker,
  anchor, offset, label), for checking a model against the items it is scored
  on. Test points stay hidden.

  ```
  uv run python -m turnbench.v2.points export > results/v2-dev-decision-points.json
  ```
