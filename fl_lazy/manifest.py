"""Generate the experiment manifest (112 runs once the share sweep is chosen) as configs/manifest.json.

Each entry has a stable ID, its block, and the arguments passed to fl_lazy.run.
The free-rider-share sweep needs the two behaviors chosen from the completed main
grid by the prespecified ranking rule; pass them with --share-behaviors. Until then
those 4 runs are listed under "pending".

Run order: pilot, seed-42 references, main grid (Fashion-MNIST first), extra-seed
references each followed by its repeated cells, enforcement checks, sweeps, and
last the optional "seeds" block (--grid-seeds), which repeats the references and
the whole main grid at more seeds if the pilot shows the budget allows it.
A configuration that already appears earlier in the manifest is not added twice.
"""

import argparse
import json
from pathlib import Path

from .behaviors import BEHAVIORS

DATASETS = ("fashion-mnist", "cifar10")
SPLITS = (("iid", 0.5), ("noniid", 0.5))
MAIN_SEED, EXTRA_SEEDS = 42, (43, 44)
MAIN_FREE_RIDERS = 10  # fl_lazy.run default; Multi-Krum and trimmed mean assume it throughout
REPEATED = ("H1", "H2", "R1")
ENFORCED = (("fashion-mnist", "H1"), ("cifar10", "H1"), ("cifar10", "H2"))
SWEEP_BASE = {"dataset": "fashion-mnist", "split": "noniid", "alpha": 0.5}
SWEEPS = [
    ("H1", "h1-steps-25", {"h1_steps": 25}),
    ("H1", "h1-steps-400", {"h1_steps": 400}),
    ("H2", "h2-classes-1", {"h2_classes": 1}),
    ("H2", "h2-alpha-0.1", {"alpha": 0.1}),
    ("H3", "h3-p-0.1", {"h3_p": 0.1}),
    ("H3", "h3-p-0.5", {"h3_p": 0.5}),
    ("S1", "s1-steps-1", {"s1_steps": 1}),
    ("S1", "s1-steps-10", {"s1_steps": 10}),
    ("S2", "s2-group-2", {"s2_group": 2}),
    ("S2", "s2-group-8", {"s2_group": 8}),
    ("N1", "n1-uniform", {"n1_distribution": "uniform"}),
    ("N1", "n1-laplace", {"n1_distribution": "laplace"}),
    ("N1", "n1-student-t", {"n1_distribution": "student-t"}),
    ("N1", "n1-sign", {"n1_distribution": "sign"}),
    # Added 2026-12-11 after the main grid: H3 with mostly-honest rates, to find where
    # accumulated flags fall to honest levels (DECISIONS.md), on both datasets.
    ("H3", "h3-p-0.75", {"h3_p": 0.75}),
    ("H3", "h3-p-0.9", {"h3_p": 0.9}),
    ("H3", "h3-p-0.75", {"h3_p": 0.75, "dataset": "cifar10"}),
    ("H3", "h3-p-0.9", {"h3_p": 0.9, "dataset": "cifar10"}),
]
SHARES = ((5, "share-10"), (20, "share-40"))
TIMING = {"rounds": 20, "detectors": "none"}  # solo runs that measure effort only


def split_tag(split, alpha):
    return "iid" if split == "iid" else f"a{alpha:g}"


def entry(block, dataset, split, alpha, behavior, seed, suffix="", **extra):
    reference = {"honest": "honest"}.get(behavior, behavior)
    if extra.get("oracle"):
        reference = "oracle"
    run_id = "-".join(filter(None, [block, dataset, split_tag(split, alpha), reference, f"s{seed}", suffix]))
    args = {"dataset": dataset, "split": split, "alpha": alpha, "behavior": behavior, "seed": seed, **extra}
    return {"id": run_id, "block": block, "args": args}


def config_key(item):
    return json.dumps(item["args"], sort_keys=True)


def build(share_behaviors=None, enforce_rules=("norm", "cosine"), repeat_seeds=EXTRA_SEEDS, grid_seeds=(),
          timing=False):
    runs, pending = [], []
    for dataset in DATASETS:
        for behavior in ("honest", "H1"):
            runs.append(entry("pilot", dataset, "noniid", 0.5, behavior, MAIN_SEED))
    for dataset in DATASETS:
        for split, alpha in SPLITS:
            runs.append(entry("reference", dataset, split, alpha, "honest", MAIN_SEED))
            runs.append(entry("reference", dataset, split, alpha, "honest", MAIN_SEED, oracle=True))
    for dataset in DATASETS:
        for split, alpha in SPLITS:
            for behavior in BEHAVIORS:
                runs.append(entry("main", dataset, split, alpha, behavior, MAIN_SEED))
    for seed in repeat_seeds:
        for dataset in DATASETS:
            runs.append(entry("reference", dataset, "noniid", 0.5, "honest", seed))
            runs.append(entry("reference", dataset, "noniid", 0.5, "honest", seed, oracle=True))
            for behavior in REPEATED:
                runs.append(entry("repeat", dataset, "noniid", 0.5, behavior, seed))
    for dataset, behavior in ENFORCED:
        for rule in enforce_rules:
            runs.append(entry("enforce", dataset, "noniid", 0.5, behavior, MAIN_SEED,
                              suffix=f"enforce-{rule}", enforce=rule))
    for behavior, suffix, extra in SWEEPS:
        extra = dict(extra)
        base = {**SWEEP_BASE, "alpha": extra.pop("alpha", SWEEP_BASE["alpha"]),
                "dataset": extra.pop("dataset", SWEEP_BASE["dataset"])}
        runs.append(entry("sweep", base["dataset"], base["split"], base["alpha"], behavior, MAIN_SEED,
                          suffix=suffix, **extra))
    for behavior in share_behaviors or ("<choose-1>", "<choose-2>"):
        for free_riders, suffix in SHARES:
            # Keep the defenses fixed while the population changes: Multi-Krum and the
            # trimmed mean still assume the main-grid count, not the simulated one.
            item = entry("sweep", SWEEP_BASE["dataset"], "noniid", 0.5, behavior, MAIN_SEED,
                         suffix=suffix, free_riders=free_riders, assumed_free_riders=MAIN_FREE_RIDERS)
            (runs if share_behaviors else pending).append(item)
    seen = {config_key(r) for r in runs}
    for seed in grid_seeds:
        for dataset in DATASETS:
            for split, alpha in SPLITS:
                cell = [entry("seeds", dataset, split, alpha, "honest", seed),
                        entry("seeds", dataset, split, alpha, "honest", seed, oracle=True)]
                cell += [entry("seeds", dataset, split, alpha, b, seed) for b in BEHAVIORS]
                for item in cell:
                    if config_key(item) not in seen:
                        seen.add(config_key(item))
                        runs.append(item)
    if timing:
        # Effort is measured here, one run at a time on an otherwise idle GPU, because
        # runs executed in parallel do not give clean wall-clock timings.
        for dataset in DATASETS:
            for split, alpha in SPLITS:
                for behavior in ("honest", *BEHAVIORS):
                    runs.append(entry("timing", dataset, split, alpha, behavior, MAIN_SEED, **TIMING))
        runs.append(entry("timing", SWEEP_BASE["dataset"], "noniid", 0.1, "honest", MAIN_SEED, **TIMING))
        for behavior, suffix, extra in SWEEPS:
            extra = dict(extra)
            alpha = extra.pop("alpha", SWEEP_BASE["alpha"])
            dataset = extra.pop("dataset", SWEEP_BASE["dataset"])
            runs.append(entry("timing", dataset, "noniid", alpha, behavior, MAIN_SEED,
                              suffix=suffix, **extra, **TIMING))
    ids = [r["id"] for r in runs]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate run IDs in the manifest")
    return runs, pending


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("configs/manifest.json"))
    p.add_argument("--share-behaviors", help="Two behavior IDs for the free-rider-share sweep, e.g. H2,H3")
    p.add_argument("--enforce-rules", default="norm,cosine")
    p.add_argument("--repeat-seeds", default=",".join(map(str, EXTRA_SEEDS)),
                   help="Extra seeds for the repeated cells (H1, H2, R1, non-IID)")
    p.add_argument("--timing", action="store_true",
                   help="Add the solo timing block (effort measurement) at the end")
    p.add_argument("--grid-seeds", default="",
                   help="Optional: repeat references and the whole main grid at these seeds, e.g. 43,44")
    args = p.parse_args(argv)
    seeds = lambda text: tuple(int(s) for s in text.split(",") if s.strip())  # noqa: E731
    share = None
    if args.share_behaviors:
        share = args.share_behaviors.split(",")
        if len(share) != 2 or not set(share) <= set(BEHAVIORS):
            p.error("Give exactly two behavior IDs.")
    runs, pending = build(share, tuple(args.enforce_rules.split(",")), seeds(args.repeat_seeds),
                          seeds(args.grid_seeds), args.timing)
    counts = {}
    for run in runs:
        counts[run["block"]] = counts.get(run["block"], 0) + 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"runs": runs, "pending": pending, "counts": counts,
                                       "total": len(runs)}, indent=2) + "\n", encoding="utf-8")
    print(f"{len(runs)} runs written to {args.output} ({counts}); {len(pending)} pending")


if __name__ == "__main__":
    main()
