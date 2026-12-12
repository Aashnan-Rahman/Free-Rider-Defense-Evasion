"""Prints the numbers the paper quotes, from the tables analysis/summarize.py writes.

Run after summarize:  python analysis/paper_numbers.py [--out analysis/out] [--global analysis/out_global]
Collapsed runs (final accuracy at chance, NaN updates late in training) are listed and
left out of the accuracy and harm statistics; their detection rounds before the
collapse still count towards the confirmation totals.
"""
import argparse
import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

DETECTORS = ["norm", "cosine", "multi-krum", "trimmed-mean", "std-dagmm"]
CODE = {"flagged": "F", "separable-unflagged": "S", "inverted": "I", "evaded": "E", "undefined": "-", "mixed": "M"}
GRID_BLOCKS = ("main", "repeat", "seeds")
CHANCE = 0.15


def read(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pp(value, sign=True):
    v = num(value)
    return "n/a" if v is None else (f"{100 * v:+.2f}" if sign else f"{100 * v:.2f}")


def cell(r):
    return r["dataset"], r["split"], r["behavior"]


def combine(seen):
    """Outcome of a cell over seeds: the majority outcome, or "mixed" when the most
    frequent outcomes tie (e.g. two seeds that disagree, or three different outcomes)."""
    ranked = Counter(seen).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "mixed", ranked[0][1]
    return ranked[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("analysis/out"))
    p.add_argument("--global", dest="naive", type=Path, default=Path("analysis/out_global"))
    args = p.parse_args()
    runs = read(args.out / "effort_accuracy.csv")
    matrix = read(args.out / "detector_matrix.csv")

    collapsed = {r["run_id"] for r in runs if num(r["accuracy"]) is not None and num(r["accuracy"]) < CHANCE}
    print("== Collapsed runs:", ", ".join(sorted(collapsed)) or "none")

    print("\n== Main grid: outcome per detector (majority over seeds, agreeing/defined), honest sizing")
    outcomes = defaultdict(list)
    confirm = defaultdict(lambda: [0, 0])
    for r in matrix:
        if r["block"] not in GRID_BLOCKS or r["enforce"]:
            continue
        if r["run_id"] not in collapsed:
            outcomes[cell(r) + (r["detector"],)].append(r["outcome"])
        if r["confirmed"] not in ("", None):
            c = confirm[cell(r) + (r["detector"],)]
            c[0] += int(float(r["confirmed"]))
            c[1] += int(float(r["riders"]))
    cells = sorted({k[:3] for k in outcomes})
    tally, by_det, by_split, agree, total = Counter(), defaultdict(Counter), defaultdict(Counter), 0, 0
    by_n = defaultdict(lambda: [0, 0])
    print("dataset split behavior | " + " | ".join(DETECTORS))
    for c in cells:
        parts = []
        for d in DETECTORS:
            seen = [o for o in outcomes[c + (d,)] if o != "undefined"]
            if not seen:
                parts.append("-")
                continue
            top, n = combine(seen)
            tally[top] += 1
            by_det[d][top] += 1
            by_split["iid" if c[1] == "iid" else "non-iid"][top] += 1
            total += 1
            agree += len(set(seen)) == 1
            by_n[len(seen)][0] += len(set(seen)) == 1
            by_n[len(seen)][1] += 1
            parts.append(f"{CODE[top]} {n}/{len(seen)}")
        print(*c, "|", " | ".join(parts))
    print("pairs by combined outcome (ties = mixed):", dict(tally), "of", sum(tally.values()))
    print("all seeds agree:", agree, "of", total)
    for n_seeds, (same, cells_n) in sorted(by_n.items(), reverse=True):
        print(f"  cells with {n_seeds} valid seeds: all agree in {same} of {cells_n}")
    print("by detector:", {d: dict(v) for d, v in by_det.items()})
    print("by split:", {s: dict(v) for s, v in by_split.items()})

    print("\n== Sensitivity of the outcome classes to the AUROC bound b and the TPR margin m")
    raw = defaultdict(list)
    for r in matrix:
        if r["block"] in GRID_BLOCKS and not r["enforce"] and r["run_id"] not in collapsed:
            a, t, f = (num(r[k]) for k in ("mean_auroc", "tpr", "fpr"))
            if None not in (a, t, f) and num(r["errors"]) in (0, None):
                raw[cell(r) + (r["detector"],)].append((a, t, f))
    for b in (0.55, 0.6, 0.65, 0.7):
        for m in (0.02, 0.05, 0.1):
            tally_bm = Counter()
            for vals in raw.values():
                seen = ["flagged" if t > f + m else "separable-unflagged" if a > b
                        else "inverted" if a < 1 - b else "evaded" for a, t, f in vals]
                tally_bm[combine(seen)[0]] += 1
            print(f"b={b} m={m}:", {k: tally_bm[k] for k in ("flagged", "separable-unflagged", "inverted", "evaded", "mixed")},
                  "of", sum(tally_bm.values()))

    print("\n== Confirmed free riders over all seeds (confirmed/riders)")
    for c in cells:
        print(*c, "|", " | ".join(f"{confirm[c + (d,)][0]}/{confirm[c + (d,)][1]}" for d in DETECTORS),
              "| any:", max(confirm[c + (d,)][0] / max(confirm[c + (d,)][1], 1) for d in DETECTORS) > 0)

    print("\n== Effort and harm per cell (collapsed runs left out)")
    by_cell = defaultdict(list)
    for r in runs:
        if r["block"] in GRID_BLOCKS and not r["enforce"] and r["run_id"] not in collapsed:
            by_cell[cell(r)].append(r)
    efforts = {}
    for c in sorted(by_cell):
        rs = by_cell[c]
        eff = [num(r["effort"]) for r in rs if num(r["effort"]) is not None]
        harm = [100 * num(r["harm_vs_all_honest"]) for r in rs if num(r["harm_vs_all_honest"]) is not None]
        acc = [100 * num(r["accuracy"]) for r in rs]
        gap = [100 * num(r["gap_vs_oracle"]) for r in rs if num(r["gap_vs_oracle"]) is not None]
        efforts.setdefault(c[2], []).extend(eff)
        n_coll = sum(1 for r in runs if cell(r) == c and r["run_id"] in collapsed and r["block"] in GRID_BLOCKS)
        print(*c, f"n={len(rs)} effort {statistics.mean(eff):.3f} acc {statistics.mean(acc):.2f} "
              f"harm {statistics.mean(harm):+.2f} [{min(harm):+.2f},{max(harm):+.2f}] pp gap-vs-oracle {statistics.mean(gap):+.2f}"
              + (f" collapsed {n_coll}" if n_coll else ""))
    print("effort by behavior:", {b: round(statistics.mean(v), 3) for b, v in sorted(efforts.items())})

    print("\n== Sweeps (seed 42): accuracy, harm, flagging detectors, confirmed per detector")
    sweep_rows = {r["run_id"]: r for r in runs if r["block"] == "sweep"}
    sweep_conf = defaultdict(dict)
    for r in matrix:
        if r["block"] == "sweep":
            sweep_conf[r["run_id"]][r["detector"]] = f"{int(float(r['confirmed'] or 0))}/{int(float(r['riders'] or 0))}"
    for rid in sorted(sweep_rows):
        r = sweep_rows[rid]
        e = num(r["effort"])
        print(rid.replace("sweep-", ""), f"riders={r['free_riders']} effort={e if e is None else round(e, 3)} "
              f"acc={pp(r['accuracy'], False)} harm={pp(r['harm_vs_all_honest'])} gap={pp(r['gap_vs_oracle'])} "
              f"flagging={r['detectors_flagging']} confirmed=" +
              " ".join(f"{d}:{sweep_conf[rid].get(d, '-')}" for d in DETECTORS))

    print("\n== Enforcement (seed 42): drop clients the rule flags each round")
    plain = {cell(r): r for r in runs if r["block"] == "main"}
    fpr = {(r["run_id"], r["detector"]): r for r in matrix if r["block"] == "enforce"}
    for r in runs:
        if r["block"] != "enforce":
            continue
        base = plain.get(cell(r))
        m = fpr.get((r["run_id"], r["enforce"]))
        print(r["run_id"], f"acc {pp(r['accuracy'], False)} (no enforcement {pp(base['accuracy'], False) if base else 'n/a'})"
              f" harm {pp(r['harm_vs_all_honest'])} gap {pp(r['gap_vs_oracle'])}",
              f"tpr {num(m['tpr']):.3f} fpr {num(m['fpr']):.3f}" if m else "")

    if (args.naive / "detector_matrix.csv").exists():
        print("\n== Naive sizing (to ||g_t||), seed 42 main grid: flagged / confirmed")
        naive = [r for r in read(args.naive / "detector_matrix.csv") if r["block"] == "main"]
        honest = {cell(r) + (r["detector"],): r for r in matrix if r["block"] == "main"}
        for d in DETECTORS:
            rows = [r for r in naive if r["detector"] == d]
            flagged = sum(r["outcome"] == "flagged" for r in rows)
            conf = sum(int(float(r["confirmed"] or 0)) for r in rows)
            riders = sum(int(float(r["riders"] or 0)) for r in rows)
            same = [honest.get(cell(r) + (d,)) for r in rows]
            h_flag = sum(1 for s in same if s and s["outcome"] == "flagged")
            h_conf = sum(int(float(s["confirmed"] or 0)) for s in same if s)
            h_riders = sum(int(float(s["riders"] or 0)) for s in same if s)
            print(f"{d}: naive flagged {flagged}/{len(rows)} confirmed {conf}/{riders}; "
                  f"honest sizing flagged {h_flag}/{len(rows)} confirmed {h_conf}/{h_riders}")
        # Only R1, N1, N3, LL and H2 differ in target norm alone between the two sizings.
        # The archived global-sizing H1 runs also used 5 SGD steps and no pixel clipping,
        # and global-sizing H3 replays before its first honest round.
        groups = {"size only (R1 N1 N3 LL H2)": {"R1", "N1", "N3", "LL", "H2"}, "H1": {"H1"}, "H3": {"H3"}}
        print("\n== Naive sizing by group: flagged / inverted / confirmed (naive -> honest)")
        for name, members in groups.items():
            for d in DETECTORS:
                rows = [r for r in naive if r["detector"] == d and r["behavior"] in members]
                same = [honest.get(cell(r) + (d,)) for r in rows]
                def tally(rs):
                    rs = [x for x in rs if x]
                    return (sum(x["outcome"] == "flagged" for x in rs), sum(x["outcome"] == "inverted" for x in rs),
                            sum(int(float(x["confirmed"] or 0)) for x in rs), sum(int(float(x["riders"] or 0)) for x in rs))
                nf, ni, nc, nr = tally(rows)
                hf, hi, hc, hr = tally(same)
                print(f"{name:28s} {d:13s} pairs {len(rows):2d}: flagged {nf}->{hf}, inverted {ni}->{hi}, "
                      f"confirmed {nc}/{nr}->{hc}/{hr}")

    replay_numbers(runs, matrix, collapsed)
    stability_numbers(args.out / "curves")


def replay_numbers(runs, matrix, collapsed):
    """R1 accuracy per completed main-grid run against both references, the reference
    difference itself, and how often R1 submissions are flagged at all."""
    print("\n== R1 accuracy per completed run (pp): all-honest minus R1, oracle minus R1")
    grid = [r for r in runs if r["block"] in GRID_BLOCKS and r["behavior"] == "R1" and not r["enforce"]
            and r["free_riders"] in ("", "10")]
    for r in sorted(grid, key=lambda x: x["run_id"]):
        if r["run_id"] in collapsed:
            print(f"{r['run_id']}: collapsed")
            continue
        print(f"{r['run_id']}: harm {pp(r['harm_vs_all_honest'])} gap {pp(r['gap_vs_oracle'])}")
    done = [r for r in grid if r["run_id"] not in collapsed]
    harms = [num(r["harm_vs_all_honest"]) for r in done if num(r["harm_vs_all_honest"]) is not None]
    gaps = [num(r["gap_vs_oracle"]) for r in done if num(r["gap_vs_oracle"]) is not None]
    print(f"R1 harm range {pp(min(harms))} .. {pp(max(harms))}, gap range {pp(min(gaps))} .. {pp(max(gaps))}")
    refs = defaultdict(list)
    for r in runs:
        if r["block"] in GRID_BLOCKS and r["run_id"] not in collapsed:
            h, o = num(r["all_honest_accuracy"]), num(r["oracle_accuracy"])
            if h is not None and o is not None:
                refs[(r["dataset"], r["split"])].append(h - o)
    for key, diffs in sorted(refs.items()):
        print(f"all-honest minus oracle {key[0]} {key[1]}: {pp(statistics.mean(diffs))} (per seed, mean over runs)")
    rows = [m for m in matrix if m["block"] in GRID_BLOCKS and m["behavior"] == "R1" and not m["enforce"]
            and m["free_riders"] in ("", "10")]
    tprs = [num(m["tpr"]) for m in rows]
    nonzero = [t for t in tprs if t]
    print(f"R1 detector records {len(rows)}, nonzero TPR {len(nonzero)}, max TPR {max(nonzero or [0]):.3f}, "
          f"confirmed {sum(int(float(m['confirmed'] or 0)) for m in rows)}, outcomes {dict(Counter(m['outcome'] for m in rows))}")


def stability_numbers(curves):
    """Per-run test-loss rise over the first 100 rounds: (L100 - min L) / min L, the round
    of the minimum, and the first round with a non-finite loss."""
    if not curves.is_dir():
        print("\n== Stability: no curves directory")
        return
    print("\n== Stability (first 100 rounds): loss rise (L100-min)/min, min round, first non-finite round")
    groups = defaultdict(list)
    for path in sorted(curves.glob("*.csv")):
        rows = [r for r in read(path) if int(r["round"]) <= 100]
        loss = [num(r["loss"]) for r in rows]
        bad = [int(r["round"]) for r, v in zip(rows, loss) if v is None or v != v or v in (float("inf"), float("-inf"))]
        finite = [(int(r["round"]), v) for r, v in zip(rows, loss) if v is not None and v == v and abs(v) != float("inf")]
        name = path.stem
        if bad:
            print(f"{name}: non-finite from round {bad[0]}, final accuracy {rows[-1]['accuracy']}")
            continue
        low_round, low = min(finite, key=lambda x: x[1])
        rise = (finite[-1][1] - low) / low
        print(f"{name}: L100 {finite[-1][1]:.3f} min {low:.3f} at round {low_round}, rise {rise:.2f}")
        m = re.search(r"cifar10-(a0\.5|iid)-(\w+?)-s\d+", name)
        if m:
            groups[(m.group(1), m.group(2))].append((rise, low_round))
    for key, vals in sorted(groups.items()):
        rises = [v[0] for v in vals]
        lows = [v[1] for v in vals]
        print(f"cifar10 {key[0]} {key[1]}: n={len(vals)} rise {min(rises):.2f}..{max(rises):.2f} "
              f"min round {min(lows)}..{max(lows)}")


if __name__ == "__main__":
    main()
