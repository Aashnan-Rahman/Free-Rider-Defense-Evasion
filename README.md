# Federated Update Evaluation

A command-line tool for analyzing detector outcomes, accuracy, and training stability in federated learning experiments. It takes existing experiment summaries and produces a JSON report. The analysis accompanies research on how plausible-looking updates affect free-rider detection and training stability.

## Quick start

Requires Node.js 22 or newer. Run these commands from the repository folder.

```sh
node evaluate.mjs --demo
node evaluate.mjs --detectors detector_matrix.csv --runs effort_accuracy.csv --curve rounds.csv
```

The demo uses synthetic records. `--curve` is optional and can be repeated to compare multiple test-loss traces. Redirect standard output to save the JSON report.

## Input columns

| File | Columns read |
| --- | --- |
| Detector summary | `run_id`, `block`, `dataset`, `split`, `behavior`, `enforce`, `detector`, `outcome`, `confirmed`, `riders` |
| Run summary | `run_id`, `accuracy`, `all_honest_accuracy`, `oracle_accuracy` |
| Loss trace | `round`, `loss` |

Accuracy values are proportions between 0 and 1. Blank reference accuracies are skipped. The `behavior` column is the configuration label used to group runs. Detector `outcome` values are `flagged`, `separable-unflagged`, `inverted`, `evaded`, or `undefined`.

## Analysis

- Group main, repeat, and seed runs by dataset, split, configuration, and detector. Use the most frequent defined seed outcome, with ties reported as `mixed`.
- Show retrospective confirmation totals separately from per-round outcomes. Confirmation counts describe the run labels and cutoff used during evaluation.
- Report accuracy gaps to matched all-honest and oracle references in percentage points. Runs with final accuracy below 15% are reported as collapsed and excluded from accuracy means and per-round outcome votes. Available confirmation counts from those runs are retained.
- Summarize the test-loss minimum and the relative increase at round 100. Report a recorded nonfinite loss separately from a missing round-100 endpoint.
