"""Summarizes the share x attack x defense grid (block "sharedef") into one CSV.

Run on the machine that holds results/:
    python -m analysis.sharedef_summary            # writes analysis/out/sharedef.csv
One row per run: attack, free-rider share, defense ("fedavg" when none), whether the
run completed, final accuracy, and the fraction of free-rider and honest submissions
the defense kept (averaged over rounds and clients). A failed run keeps its error and
the round it reached, so diverged runs stay visible instead of disappearing.
"""
import argparse
import csv
import json
import re
from pathlib import Path

PATTERN = re.compile(r"sharedef-(?P<dataset>.+)-(?P<split>a[\d.]+|iid)-(?P<attack>[^-]+)-s(?P<seed>\d+)-"
                     r"(?P<defense>.+)-f(?P<share>\d+)$")


def summarize(results: Path):
    rows = []
    for run in sorted(results.glob("sharedef-*")):
        m = PATTERN.match(run.name)
        if not m or not (run / "rounds.csv").exists():
            continue
        with open(run / "rounds.csv", encoding="utf-8") as handle:
            rounds = list(csv.DictReader(handle))
        summary = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else {}
        kept = {True: [0, 0], False: [0, 0]}
        if (run / "clients.csv").exists():
            with open(run / "clients.csv", encoding="utf-8") as handle:
                for r in csv.DictReader(handle):
                    k = kept[r["designated"] == "True"]
                    k[0] += r["retained"] == "True"
                    k[1] += 1
        completed = summary.get("completed", True) and len(rounds) >= 100
        rows.append({
            "run_id": run.name, "dataset": m["dataset"], "split": m["split"], "attack": m["attack"],
            "seed": m["seed"], "defense": m["defense"], "share": int(m["share"]),
            "completed": completed, "rounds": len(rounds),
            "accuracy": rounds[-1]["accuracy"] if completed and rounds else "",
            "rider_kept": f"{kept[True][0] / kept[True][1]:.4f}" if kept[True][1] else "",
            "honest_kept": f"{kept[False][0] / kept[False][1]:.4f}" if kept[False][1] else "",
            "error": summary.get("error", ""),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results")
    parser.add_argument("--output", default="analysis/out/sharedef.csv")
    args = parser.parse_args()
    rows = summarize(Path(args.results))
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} share-grid runs, {sum(not r['completed'] for r in rows)} not completed -> {args.output}")


if __name__ == "__main__":
    main()
