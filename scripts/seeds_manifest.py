"""Writes configs/seeds_more.json: the main grid (references and all 13 attacks, all four
settings) at more seeds, in block "seeds" so the summary pools them with seeds 42-44.

    python scripts/seeds_manifest.py 45,46
CIFAR-10 runs come first because they take about four times longer.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl_lazy.manifest import BEHAVIORS, DATASETS, SPLITS, entry  # noqa: E402

seeds = [int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "45,46").split(",")]
runs = []
for seed in seeds:
    for dataset in DATASETS:
        for split, alpha in SPLITS:
            runs.append(entry("seeds", dataset, split, alpha, "honest", seed))
            runs.append(entry("seeds", dataset, split, alpha, "honest", seed, oracle=True))
            runs += [entry("seeds", dataset, split, alpha, b, seed) for b in BEHAVIORS]
runs.sort(key=lambda r: (r["args"]["dataset"] != "cifar10", r["args"]["seed"]))
Path("configs/seeds_more.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
print(f"{len(runs)} runs for seeds {seeds} written to configs/seeds_more.json")
