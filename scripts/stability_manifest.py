"""Writes configs/stability.json: the follow-up runs on replay instability (2026-12-11).

Three CIFAR-10 non-IID runs (H1 s42, R1 s43, H3 s44) collapsed to NaN late in training,
and every replay run (R1, H3) on CIFAR-10 showed test loss rising after about round 50.
These runs estimate how often replay collapses and whether the rising loss turns into harm:
  - 100 rounds, seeds 45-48: honest, R1, H3, and N1 (noise at the same honest size, no replay);
  - 200 rounds, seed 42: honest, R1, H3, N1 on non-IID, honest and R1 on IID;
  - lr 0.05, seed 42: honest and R1 on non-IID (is it the learning rate's edge of stability?).
Kept in its own manifest and block so the main tables stay as prespecified.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fl_lazy.manifest import entry

runs = []
for seed in (45, 46, 47, 48):
    for b in ("honest", "R1", "H3", "N1"):
        runs.append(entry("stability", "cifar10", "noniid", 0.5, b, seed))
for b in ("honest", "R1", "H3", "N1"):
    runs.append(entry("stability", "cifar10", "noniid", 0.5, b, 42, "r200", rounds=200))
for b in ("honest", "R1"):
    runs.append(entry("stability", "cifar10", "iid", 0.5, b, 42, "r200", rounds=200))
for b in ("honest", "R1"):
    runs.append(entry("stability", "cifar10", "noniid", 0.5, b, 42, "lr0.05", learning_rate=0.05))
runs.sort(key=lambda r: "r200" not in r["id"])  # longest first
Path("configs/stability.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
print(f"{len(runs)} runs written to configs/stability.json")
