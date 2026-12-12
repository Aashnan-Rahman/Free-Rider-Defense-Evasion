"""Writes configs/share_defense.json: accuracy vs free-rider share, attack and defense (2026-12-11).

Fashion-MNIST, Dirichlet alpha 0.5, seed 42. Five representative attacks (L1 zero,
N1 noise, R1 replay, H2 mimicry, S2 copying), free-rider share 10-50%, and six servers:
plain FedAvg or excluding the clients flagged by one defense each round (--enforce).
Excluding Multi-Krum's unselected clients is Multi-Krum aggregation; for the trimmed
mean it excludes clients whose share of trimmed coordinates is an outlier. Honest runs
(no free riders) under each server are the references. Multi-Krum keeps f = 10.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_lazy.manifest import entry  # noqa: E402

CLIENTS = 50
DEFENSES = [None, "norm", "cosine", "multi-krum", "trimmed-mean", "std-dagmm"]
runs = []
for d in DEFENSES:
    extra = {"enforce": d} if d else {}
    runs.append(entry("sharedef", "fashion-mnist", "noniid", 0.5, "honest", 42, f"{d or 'fedavg'}-f0",
                      free_riders=0, assumed_free_riders=10, **extra))
for share in (10, 20, 30, 40, 50):
    for b in ("L1", "N1", "R1", "H2", "S2"):
        for d in DEFENSES:
            extra = {"enforce": d} if d else {}
            runs.append(entry("sharedef", "fashion-mnist", "noniid", 0.5, b, 42,
                              f"{d or 'fedavg'}-f{share}", free_riders=CLIENTS * share // 100, assumed_free_riders=10, **extra))
Path("configs/share_defense.json").write_text(json.dumps({"runs": runs}, indent=1), encoding="utf-8")
print(f"{len(runs)} runs written to configs/share_defense.json")
