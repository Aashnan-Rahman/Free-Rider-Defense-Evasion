"""Writes configs/dagmm_check.json: a sanity check of the STD-DAGMM port (2026-12-11).

In the main grid (10 free riders) STD-DAGMM misses even zero updates (L1). The original
paper evaluates far fewer free riders. These runs check whether our port catches a
single free rider (zero, random, replay unscaled and replay at honest size), and replay
with 3 riders, on Fashion-MNIST IID, seed 42. If it does, the main-grid result is about
groups of similar free riders forming their own dense mixture component, not a bug.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_lazy.manifest import entry  # noqa: E402

runs = []
for b, extra in [("L1", {}), ("L2", {}), ("R1", {"magnitude": "global"}), ("R1", {})]:
    tag = "f1" + ("-global" if extra else "")
    runs.append(entry("dagmmcheck", "fashion-mnist", "iid", 0.5, b, 42, tag, free_riders=1, **extra))
runs.append(entry("dagmmcheck", "fashion-mnist", "iid", 0.5, "R1", 42, "f3", free_riders=3))
Path("configs/dagmm_check.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
print(f"{len(runs)} runs written to configs/dagmm_check.json")
