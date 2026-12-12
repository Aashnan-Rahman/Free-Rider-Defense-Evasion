"""Pick the two behaviors for the free-rider-share sweep with the prespecified rule.

Rule (fixed 2026-12-10, before any main-grid result existed; details.md asks for the
"two stealthiest attacks"): among the main-grid runs in the sweep's own setting
(Fashion-MNIST, non-IID alpha 0.5, seed 42), rank behaviors by
  1. how many detectors flag them (fewest first),
  2. how many detectors separate them without flagging (fewest first),
  3. the highest mean AUROC any detector reaches (lowest first),
  4. behavior ID, for a deterministic tie-break,
and take the first two. Prints "A,B". Fails if any of the 13 runs is missing.
"""

import argparse
import json
from pathlib import Path

from .behaviors import BEHAVIORS
from .manifest import MAIN_SEED, SWEEP_BASE
from .metrics import classify


def stealth_key(behavior, detectors):
    results = [classify(d["mean_auroc"], d["tpr"], d["fpr"], len(d["errors"])) for d in detectors.values()]
    flagged = sum(1 for r in results if r["flagged"])
    separable = sum(1 for r in results if r["outcome"] == "separable-unflagged")
    highest = max((d["mean_auroc"] for d in detectors.values() if d["mean_auroc"] is not None), default=0.0)
    return (flagged, separable, highest, behavior)


def choose(results_dir):
    keys = []
    for behavior in BEHAVIORS:
        run_id = f"main-{SWEEP_BASE['dataset']}-a{SWEEP_BASE['alpha']:g}-{behavior}-s{MAIN_SEED}"
        summary = results_dir / run_id / "summary.json"
        if not summary.exists():
            raise SystemExit(f"Missing main-grid run {run_id}; the rule needs all {len(BEHAVIORS)}.")
        result = json.loads(summary.read_text(encoding="utf-8"))
        if not result.get("completed"):
            raise SystemExit(f"Main-grid run {run_id} did not complete.")
        keys.append(stealth_key(behavior, result["detectors"]))
    keys.sort()
    return [key[-1] for key in keys[:2]], keys


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--record", type=Path, help="Also write the full ranking to this JSON file")
    args = p.parse_args(argv)
    chosen, ranking = choose(args.results)
    if args.record:
        args.record.write_text(json.dumps({
            "chosen": chosen,
            "ranking": [dict(zip(("flagged", "separable_unflagged", "highest_auroc", "behavior"), k))
                        for k in ranking],
        }, indent=2) + "\n", encoding="utf-8")
    print(",".join(chosen))


if __name__ == "__main__":
    main()
