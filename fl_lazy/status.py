"""Show where the batch stands: every manifest run's status, progress and an ETA.

Usage: python -m fl_lazy.status [--manifest configs/manifest.json] [--results results] [--all]

Writes <results>/status.csv with one row per manifest run and prints a summary per
block, the runs in progress or failed, and an estimate of the remaining GPU time
from the median duration of completed runs of the same dataset.
"""

import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import median
import time

RUNNING_IF_WRITTEN_WITHIN = 15 * 60  # seconds


def inspect(run, results):
    folder = results / run["id"]
    row = {"id": run["id"], "block": run["block"], "dataset": run["args"]["dataset"],
           "behavior": run["args"]["behavior"], "seed": run["args"]["seed"], "status": "not started",
           "rounds_done": 0, "accuracy": "", "elapsed_seconds": "", "finished_utc": "", "error": ""}
    if not folder.exists():
        return row
    rounds = folder / "rounds.csv"
    if rounds.exists():
        with rounds.open(encoding="utf-8") as handle:
            row["rounds_done"] = max(0, sum(1 for _ in handle) - 1)
    summary = folder / "summary.json"
    if summary.exists():
        result = json.loads(summary.read_text(encoding="utf-8"))
        if result.get("completed"):
            row.update(status="done", accuracy=result.get("accuracy"),
                       elapsed_seconds=result.get("elapsed_seconds"), finished_utc=result.get("finished_utc", ""))
        else:
            row.update(status="failed", error=result.get("error", ""))
        return row
    newest = max((p.stat().st_mtime for p in folder.iterdir()), default=folder.stat().st_mtime)
    row["status"] = "running" if time.time() - newest < RUNNING_IF_WRITTEN_WITHIN else "stalled"
    return row


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifest", type=Path, default=Path("configs/manifest.json"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--all", action="store_true", help="Print every run, not just a summary")
    args = p.parse_args(argv)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    rows = [inspect(run, args.results) for run in manifest["runs"]]

    args.results.mkdir(parents=True, exist_ok=True)
    with (args.results / "status.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    blocks = defaultdict(Counter)
    for row in rows:
        blocks[row["block"]][row["status"]] += 1
    print(f"{datetime.now():%Y-%m-%d %H:%M}  manifest: {len(rows)} runs, "
          f"{len(manifest.get('pending', []))} pending a decision")
    statuses = ("done", "running", "failed", "stalled", "not started")
    print(f"{'block':<10}" + "".join(f"{s:>13}" for s in statuses))
    for block, counts in blocks.items():
        print(f"{block:<10}" + "".join(f"{counts[s]:>13}" for s in statuses))
    total = Counter(row["status"] for row in rows)
    print(f"{'total':<10}" + "".join(f"{total[s]:>13}" for s in statuses))

    for row in rows:
        if args.all or row["status"] in ("running", "failed", "stalled"):
            extra = row["error"][:80] if row["status"] == "failed" else f"round {row['rounds_done']}"
            print(f"  {row['status']:<11} {row['id']}  {extra}")

    durations = defaultdict(list)
    for row in rows:
        if row["status"] == "done" and row["elapsed_seconds"]:
            durations[row["dataset"]].append(float(row["elapsed_seconds"]))
    remaining = Counter(row["dataset"] for row in rows if row["status"] != "done")
    estimate, unknown = 0.0, []
    for dataset, count in remaining.items():
        if durations[dataset]:
            estimate += count * median(durations[dataset])
        else:
            unknown.append(dataset)
    if remaining:
        note = f" (no completed {', '.join(unknown)} run yet to estimate from)" if unknown else ""
        print(f"Remaining: {sum(remaining.values())} runs, about {estimate / 3600:.1f} GPU hours{note}")
    print(f"Per-run table: {args.results / 'status.csv'}")


if __name__ == "__main__":
    main()
