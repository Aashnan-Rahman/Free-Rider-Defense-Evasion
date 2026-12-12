"""Build the result tables and the main figure from saved runs.

Usage: python analysis/summarize.py [--results results] [--output analysis/out]

Outputs:
  detector_matrix.csv   one row per run and detector: AUROC, TPR, FPR, separable, flagged, outcome
  evasion_main.csv      main-grid behavior x detector outcome: "flagged" (caught by the
                        detector's own rule), "separable-unflagged" (AUROC above the bound
                        but no real flags), "inverted" (AUROC below 1 - bound: free riders
                        look more normal than honest clients), "evaded" or "undefined"
  effort_accuracy.csv   one row per run: effort ratio, final accuracy, harm vs references
  cells.csv             per dataset/split/behavior cell: seed count, then mean, sd, min and max
                        over seeds of effort, accuracy, harm and detector counts
  cells_detectors.csv   per cell and detector: AUROC/TPR/FPR mean and sd over seeds, and in
                        how many seeds the detector flagged or separated the behavior
  confirmation_main.csv main-grid behavior x detector, accumulated over all rounds: how many
                        free riders were flagged in more rounds than any honest client,
                        and in at least 3 ("confirmed k/n"), counting from round 2. A
                        flag-counting defense could act on these with no honest client
                        confirmed. detector_matrix.csv also gives the
                        per-client flag counts and their AUROC (count_auroc)
  effort_harm.png       effort (x), harm (y), detectors that flag it (colour); needs matplotlib
"""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median, stdev
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fl_lazy.metrics import auroc, classify  # noqa: E402


def load_runs(root):
    runs = []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        summary, config = folder / "summary.json", folder / "config.json"
        if not (summary.exists() and config.exists()):
            continue
        result = json.loads(summary.read_text(encoding="utf-8"))
        if result.get("completed"):
            settings = json.loads(config.read_text(encoding="utf-8"))
            if not settings.get("smoke"):
                runs.append({"path": folder, "config": settings, "summary": result})
    return runs


def cell_key(config, *, oracle=False):
    return (config["dataset"], config["split"], config["alpha"] if config["split"] == "noniid" else None,
            config["seed"], config["clients"], config["rounds"], config["batch_size"],
            config["learning_rate"], config.get("model", "small"), config["device_name"], config["device"],
            config["torch_threads"], tuple(config["designated_clients"]) if oracle else ())


BEHAVIOR_PARAMS = ("h1_steps", "h1_batch", "h1_sgd_steps", "h1_lr", "h1_tv", "h1_l2", "h2_classes",
                   "h2_recipe", "h3_p", "s1_steps", "s2_group", "n1_distribution", "replay_noise", "r2_beta", "magnitude")


def timing_key(config, honest=False):
    """Which solo timing run measures this run's effort: same data, model and behavior settings.
    The free-rider count, seed, detectors and enforcement do not change per-client work."""
    base = (config["dataset"], config["split"], config["alpha"] if config["split"] == "noniid" else None,
            config.get("model", "small"), config["learning_rate"], config["batch_size"], config["device_name"])
    if honest:
        return (*base, "honest")
    return (*base, config["behavior"], tuple(config.get(k) for k in BEHAVIOR_PARAMS))


def solo_effort(timing_run, timing_honest):
    """Median over the timing run's designated clients of mean time per round relative to
    the same client's honest training, both measured in solo runs."""
    own, honest = per_client_seconds(timing_run["path"]), per_client_seconds(timing_honest["path"])
    ratios = [own[c] / honest[c] for c in timing_run["config"]["designated_clients"]
              if c in own and honest.get(c)]
    return median(ratios) if ratios else None


def split_tag(config):
    return "iid" if config["split"] == "iid" else f"a{config['alpha']:g}"


def per_client_seconds(path):
    """Mean submission time per round for each client that submitted."""
    totals = defaultdict(list)
    with (path / "clients.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["actual"] != "excluded":
                totals[int(row["client"])].append(float(row["total_seconds"]))
    return {client: mean(values) for client, values in totals.items()}


def effort(run, reference):
    """Median over designated clients of their mean time per round relative to honest training."""
    config = run["config"]
    designated = config["designated_clients"]
    own = per_client_seconds(run["path"])
    if reference is not None:
        honest = per_client_seconds(reference["path"])
        ratios = [own[c] / honest[c] for c in designated if c in own and honest.get(c)]
        return (median(ratios) if ratios else None), "matched all-honest reference, same client"
    samples = {p["client"]: p["samples"] for p in json.loads((run["path"] / "partitions.json").read_text())}
    honest_rate = mean(own[c] / samples[c] for c in own if c not in designated)
    ratios = [own[c] / (honest_rate * samples[c]) for c in designated if c in own]
    return (median(ratios) if ratios else None), "honest clients in the same run, per sample"


def spread(rows, field, extremes=True):
    """Mean, sample sd (needs 2 seeds), and optionally min and max of a field over seeds."""
    values = [r[field] for r in rows if r[field] is not None]
    result = {f"{field}_mean": mean(values) if values else None,
              f"{field}_sd": stdev(values) if len(values) > 1 else None}
    if extremes:
        result.update({f"{field}_min": min(values) if values else None,
                       f"{field}_max": max(values) if values else None})
    return result


CONFIRM_FROM_ROUND = 2  # round 1 is start-up: no g_t yet, so g-based attacks send u = 0
CONFIRM_MINIMUM = 3     # a single stray flag never confirms a client


def accumulated_flags(path, designated, first_round=CONFIRM_FROM_ROUND, minimum=CONFIRM_MINIMUM):
    """Per detector: flags per client summed over rounds >= first_round (designated = free rider).

    A defense that counts flags over time confirms a client once its count passes a
    threshold. With the threshold just above the most-flagged honest client (and at
    least `minimum`), no honest client is confirmed, and `confirmed` free riders are caught.
    """
    counts = defaultdict(lambda: defaultdict(int))
    with open(path / "scores.csv", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if int(row["round"]) >= first_round:
                counts[row["detector"]][int(row["client"])] += row["flag"] == "True"
    result = {}
    for name, per_client in counts.items():
        clients = sorted(per_client)
        riders = [per_client[c] for c in clients if c in designated]
        honest = [per_client[c] for c in clients if c not in designated]
        if not riders or not honest:
            continue
        result[name] = {
            "rider_flags_median": median(riders), "rider_flags_max": max(riders),
            "honest_flags_median": median(honest), "honest_flags_max": max(honest),
            "confirmed": sum(1 for f in riders if f > max(honest) and f >= minimum), "riders": len(riders),
            "count_auroc": auroc([per_client[c] for c in clients], [c in designated for c in clients]),
        }
    return result


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--output", type=Path, default=Path("analysis/out"))
    args = p.parse_args(argv)
    runs = load_runs(args.results)
    if not runs:
        raise SystemExit(f"No completed runs under {args.results}")
    args.output.mkdir(parents=True, exist_ok=True)

    timing = [r for r in runs if r["config"]["block"] == "timing"]
    runs = [r for r in runs if r["config"]["block"] != "timing"]
    timing_runs = {timing_key(r["config"]): r for r in timing if r["config"]["behavior"] != "honest"}
    timing_honest = {timing_key(r["config"], honest=True): r for r in timing if r["config"]["behavior"] == "honest"}

    references = {}
    for run in runs:
        config = run["config"]
        if config["behavior"] == "honest" and not config.get("enforce"):
            kind = "oracle" if config.get("oracle") else "honest"
            ref_key = (kind, cell_key(config, oracle=kind == "oracle"))
            if ref_key not in references or config["block"] == "reference":
                references[ref_key] = run

    matrix, outcomes, cells, cell_detectors = [], [], defaultdict(list), defaultdict(list)
    evasion, confirmation = defaultdict(dict), defaultdict(dict)
    for run in runs:
        config, summary = run["config"], run["summary"]
        if config["behavior"] == "honest":
            continue
        honest_ref = references.get(("honest", cell_key(config)))
        oracle_ref = references.get(("oracle", cell_key(config, oracle=True)))
        solo, solo_ref = timing_runs.get(timing_key(config)), timing_honest.get(timing_key(config, honest=True))
        if solo and solo_ref:
            ratio, source = solo_effort(solo, solo_ref), f"solo timing block ({solo['config']['run_id']})"
        else:
            ratio, source = effort(run, honest_ref)
            source += "; same-run timing, not clean if runs shared the GPU"
        acc = summary["accuracy"]
        honest_acc = honest_ref["summary"]["accuracy"] if honest_ref else None
        oracle_acc = oracle_ref["summary"]["accuracy"] if oracle_ref else None
        detectors = summary["detectors"]
        results = {name: classify(d["mean_auroc"], d["tpr"], d["fpr"], len(d["errors"]))
                   for name, d in detectors.items()}
        caught = sum(1 for r in results.values() if r["flagged"])
        separable_only = sum(1 for r in results.values() if r["outcome"] == "separable-unflagged")
        inverted = sum(1 for r in results.values() if r["outcome"] == "inverted")
        common = {"run_id": config["run_id"], "block": config["block"], "dataset": config["dataset"],
                  "split": split_tag(config), "behavior": config["behavior"], "seed": config["seed"],
                  "free_riders": config["free_riders"], "enforce": config.get("enforce") or ""}
        accumulated = accumulated_flags(run["path"], set(config["designated_clients"]))
        for name, d in detectors.items():
            acc_flags = accumulated.get(name, {})
            matrix.append({**common, "detector": name, "kind": d["kind"], "mean_auroc": d["mean_auroc"],
                           "auroc_rounds": d["auroc_rounds"], "tpr": d["tpr"], "fpr": d["fpr"],
                           "scored_rounds": d.get("scored_rounds", config["rounds"] - len(d["errors"])),
                           **results[name], "median_first_flag_round": d["median_first_flag_round"],
                           "designated_never_flagged": d["designated_never_flagged"],
                           "errors": len(d["errors"]), **acc_flags})
            if config["block"] == "main":
                cell = (config["dataset"], split_tag(config), config["behavior"])
                evasion[cell][name] = results[name]["outcome"]
                if acc_flags:
                    confirmation[cell][name] = f"{acc_flags['confirmed']}/{acc_flags['riders']}"
        outcome = {**common, "effort": ratio, "effort_source": source, "accuracy": acc,
                   "all_honest_accuracy": honest_acc, "oracle_accuracy": oracle_acc,
                   "harm_vs_all_honest": None if honest_acc is None else honest_acc - acc,
                   "gap_vs_oracle": None if oracle_acc is None else oracle_acc - acc,
                   "detectors_flagging": caught, "detectors_separable_unflagged": separable_only,
                   "detectors_inverted": inverted,
                   "detectors_total": len(detectors),
                   "honest_reference": honest_ref["config"]["run_id"] if honest_ref else "",
                   "oracle_reference": oracle_ref["config"]["run_id"] if oracle_ref else ""}
        outcomes.append(outcome)
        if not config.get("enforce") and config["block"] in ("main", "repeat", "seeds"):
            cell = (config["dataset"], split_tag(config), config["behavior"])
            cells[cell].append(outcome)
            for row in matrix[-len(detectors):]:  # this run's detector rows, appended above
                cell_detectors[(*cell, row["detector"])].append(row)

    write_csv(args.output / "detector_matrix.csv", matrix)
    write_csv(args.output / "effort_accuracy.csv", outcomes)
    detector_names = sorted({row["detector"] for row in matrix})
    write_csv(args.output / "evasion_main.csv", [
        {"dataset": ds, "split": sp, "behavior": b, **{n: labels.get(n, "") for n in detector_names}}
        for (ds, sp, b), labels in sorted(evasion.items())
    ])
    write_csv(args.output / "confirmation_main.csv", [
        {"dataset": ds, "split": sp, "behavior": b, **{n: labels.get(n, "") for n in detector_names}}
        for (ds, sp, b), labels in sorted(confirmation.items())
    ])

    write_csv(args.output / "cells.csv", [
        {"dataset": ds, "split": sp, "behavior": b, "seeds": len(rows),
         "seed_list": " ".join(str(r["seed"]) for r in sorted(rows, key=lambda r: r["seed"])),
         **{k: v for f in ("effort", "accuracy", "harm_vs_all_honest", "gap_vs_oracle",
                           "detectors_flagging", "detectors_separable_unflagged", "detectors_inverted")
            for k, v in spread(rows, f).items()}}
        for (ds, sp, b), rows in sorted(cells.items())
    ])
    write_csv(args.output / "cells_detectors.csv", [
        {"dataset": ds, "split": sp, "behavior": b, "detector": name, "seeds": len(rows),
         **{k: v for f in ("mean_auroc", "tpr", "fpr") for k, v in spread(rows, f, extremes=False).items()},
         "flagged_seeds": sum(1 for r in rows if r["flagged"]),
         "separable_seeds": sum(1 for r in rows if r["separable"]),
         "inverted_seeds": sum(1 for r in rows if r.get("inverted")),
         "undefined_seeds": sum(1 for r in rows if r["outcome"] == "undefined"),
         "outcomes": " ".join(r["outcome"] for r in sorted(rows, key=lambda r: r["seed"])),
         "consistent": len({r["outcome"] for r in rows}) == 1}
        for (ds, sp, b, name), rows in sorted(cell_detectors.items())
    ])
    figure(outcomes, args.output / "effort_harm.png")
    print(f"{len(runs)} completed runs; tables written to {args.output}")


def figure(outcomes, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping the figure")
        return
    rows = [r for r in outcomes if r["block"] == "main" and r["effort"] is not None
            and r["harm_vs_all_honest"] is not None]
    if not rows:
        return
    panels = sorted({(r["dataset"], r["split"]) for r in rows})
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.6), squeeze=False)
    for axis, (dataset, split) in zip(axes[0], panels):
        subset = [r for r in rows if (r["dataset"], r["split"]) == (dataset, split)]
        scatter = axis.scatter([max(r["effort"], 1e-4) for r in subset],
                               [100 * r["harm_vs_all_honest"] for r in subset],
                               c=[r["detectors_flagging"] for r in subset], cmap="viridis",
                               vmin=0, vmax=max(r["detectors_total"] for r in subset), s=36)
        for r in subset:
            axis.annotate(r["behavior"], (max(r["effort"], 1e-4), 100 * r["harm_vs_all_honest"]),
                          fontsize=7, xytext=(3, 3), textcoords="offset points")
        axis.set_xscale("log")
        axis.set_xlabel("Effort (relative to honest training)")
        axis.set_title(f"{dataset}, {split}", fontsize=9)
        axis.axhline(0, color="0.8", linewidth=0.8)
    axes[0][0].set_ylabel("Accuracy lost vs all-honest (points)")
    fig.colorbar(scatter, ax=axes[0].tolist(), label="Detectors whose rule flags it")
    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
