"""Writes the paper's generated tables and plot data into paper/generated/.

Run after analysis/summarize.py (and with analysis/out/curves/ fetched for the loss figure):
    python analysis/paper_tables.py
Every number in these files comes from analysis/out (honest sizing) and
analysis/out_global (the archived naive-sizing runs). Collapsed runs (final accuracy at
chance) are left out of outcomes, accuracy and harm; their flags before the collapse
still count towards confirmation.
"""
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("analysis/out")
NAIVE = Path("analysis/out_global")
DEST = Path("paper/generated")
GRID = ("main", "repeat", "seeds")
CHANCE = 0.15
SETTINGS = [("fashion-mnist", "iid"), ("fashion-mnist", "a0.5"), ("cifar10", "iid"), ("cifar10", "a0.5")]
ATTACKS = ["L1", "L2", "L3", "R1", "R2", "N1", "N3", "LL", "H1", "H2", "H3", "S1", "S2"]
DETECTORS = ["norm", "cosine", "multi-krum", "trimmed-mean", "std-dagmm"]
LETTER = {"flagged": "F", "separable-unflagged": "S", "inverted": "I", "evaded": "E", "mixed": "M"}
SETTING_LABELS = ["Fashion-MNIST, IID", "Fashion-MNIST, non-IID", "CIFAR-10, IID", "CIFAR-10, non-IID"]


def combine(seen):
    """Outcome of a cell over seeds: the majority outcome, or "mixed" when the most
    frequent outcomes tie."""
    ranked = Counter(seen).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "mixed", ranked[0][1]
    return ranked[0]


def read(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def key(r):
    return r["dataset"], r["split"], r["behavior"]


def header(groups):
    top = " & ".join(rf"\multicolumn{{5}}{{c}}{{{g}}}" for g in groups)
    rules = " ".join(rf"\cmidrule(lr){{{2 + 5 * i}-{6 + 5 * i}}}" for i in range(len(groups)))
    sub = " & ".join(["Nm & Cs & MK & TM & DG"] * len(groups))
    return f"\\toprule\n & {top} \\\\\n{rules}\nAttack & {sub} \\\\\n\\midrule\n"


GROUPS = ["FMNIST IID", r"FMNIST $\alpha{=}0.5$", "CIFAR IID", r"CIFAR $\alpha{=}0.5$"]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    runs = read(OUT / "effort_accuracy.csv")
    matrix = read(OUT / "detector_matrix.csv")
    collapsed = {r["run_id"] for r in runs if num(r["accuracy"]) is not None and num(r["accuracy"]) < CHANCE}

    outcomes, confirm = defaultdict(list), defaultdict(lambda: [0, 0])
    for r in matrix:
        if r["block"] not in GRID or r["enforce"]:
            continue
        k = key(r) + (r["detector"],)
        if r["run_id"] not in collapsed and r["outcome"] in LETTER:
            outcomes[k].append(r["outcome"])
        if num(r["confirmed"]) is not None:
            confirm[k][0] += int(num(r["confirmed"]))
            confirm[k][1] += int(num(r["riders"]))

    # Table: per-round outcome, majority over seeds.
    lines, tally, agree, total = [], Counter(), 0, 0
    for a in ATTACKS:
        cells = []
        for ds, sp in SETTINGS:
            for d in DETECTORS:
                seen = outcomes[(ds, sp, a, d)]
                top, n = combine(seen)
                tally[top] += 1
                total += 1
                agree += n == len(seen)
                mark = "" if n == len(seen) else r"$^\dagger$"
                cells.append(rf"\o{LETTER[top]}{mark}")
        lines.append(f"{a} & " + " & ".join(cells) + r" \\")
    (DEST / "outcome_table.tex").write_text(header(GROUPS) + "\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")

    # Appendix table: mean per-round AUROC, pooled TPR and FPR per attack, defense and
    # setting, averaged over the seeds that did not diverge.
    raw = defaultdict(list)
    for r in matrix:
        if r["block"] in GRID and not r["enforce"] and r["run_id"] not in collapsed:
            vals = tuple(num(r[k]) for k in ("mean_auroc", "tpr", "fpr"))
            if None not in vals:
                raw[key(r) + (r["detector"],)].append(vals)

    def short(v):
        # IEEE style keeps the zero before the decimal point.
        return f"{v:.2f}"

    lines = []
    for (ds, sp), label in zip(SETTINGS, SETTING_LABELS):
        lines.append(rf"\multicolumn{{16}}{{@{{}}l}}{{\emph{{{label}}}}} \\")
        for a in ATTACKS:
            cells = []
            for d in DETECTORS:
                vals = raw[(ds, sp, a, d)]
                if not vals:
                    cells += ["--"] * 3
                    continue
                cells += [short(statistics.mean(v[i] for v in vals)) for i in range(3)]
            lines.append(f"{a} & " + " & ".join(cells) + r" \\")
        if (ds, sp) != SETTINGS[-1]:
            lines.append(r"\midrule")
    (DEST / "metrics_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table: confirmed free riders over all seeds.
    lines, never = [], []
    for a in ATTACKS:
        cells, any_setting = [], 0
        for ds, sp in SETTINGS:
            hit = False
            for d in DETECTORS:
                c, n = confirm[(ds, sp, a, d)]
                hit |= c > 0
                cells.append(r"\cz" if c == 0 else (rf"\cf{{{c}}}" if c == n else str(c)))
            any_setting += hit
        if any_setting == 0:
            never.append(a)
        lines.append(f"{a} & " + " & ".join(cells) + r" \\")
    (DEST / "confirm_table.tex").write_text(header(GROUPS) + "\n".join(lines) + "\n\\bottomrule\n", encoding="utf-8")

    # Effort, harm and gap per attack and setting.
    by = defaultdict(list)
    for r in runs:
        if r["block"] in GRID and not r["enforce"] and r["run_id"] not in collapsed:
            by[key(r)].append(r)
    collapses = Counter(key(r) for r in runs if r["run_id"] in collapsed and r["block"] in GRID)

    def mean(rows, field, scale=100):
        vals = [num(r[field]) for r in rows if num(r[field]) is not None]
        return scale * statistics.mean(vals) if vals else None

    lines, scatter = [], []
    # Rows grouped by attack category, as in the attack table (Table II).
    category_ends = {"L3", "R2", "LL", "H2"}
    for a in ATTACKS:
        eff = [mean(by[(ds, sp, a)], "effort", 1) for ds, sp in SETTINGS]
        gaps = [mean(by[(ds, sp, a)], "gap_vs_oracle") for ds, sp in SETTINGS]
        # Effort as a percentage of honest training, mean over IID and non-IID.
        cells = [f"{100 * statistics.mean(eff[:2]):.1f}", f"{100 * statistics.mean(eff[2:]):.1f}"]
        for (ds, sp), g in zip(SETTINGS, gaps):
            star = r"$^\ast$" if collapses[(ds, sp, a)] else ""
            cells.append(f"{g:+.2f}{star}".replace("-", "$-$", 1) if g < 0 else f"{g:+.2f}{star}")
        lines.append(f"{a} & " + " & ".join(cells) + r" \\" + ("\n\\midrule" if a in category_ends else ""))
        confirmed_settings = sum(any(confirm[(ds, sp, a, d)][0] > 0 for d in DETECTORS) for ds, sp in SETTINGS)
        scatter.append((a, statistics.mean(eff), statistics.mean(gaps), confirmed_settings))
    (DEST / "effort_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (DEST / "effort_gap.dat").open("w", encoding="utf-8") as f:
        # Label positions chosen by hand so the attack names do not overlap.
        anchors = {"L1": "east", "L2": "south", "L3": "south west", "R1": "west", "R2": "north east",
                   "N1": "north", "N3": "west", "LL": "south", "H1": "east", "H2": "west",
                   "H3": "west", "S1": "west", "S2": "west"}
        f.write("attack effort gap confirmed anchor\n")
        for a, e, g, c in scatter:
            f.write(f"{a} {e:.4f} {g:.3f} {c} {anchors.get(a, 'south')}\n")

    # Naive vs honest sizing, seed 42 main grid.
    lines = []
    if (NAIVE / "detector_matrix.csv").exists():
        naive = [r for r in read(NAIVE / "detector_matrix.csv") if r["block"] == "main"]
        honest = {key(r) + (r["detector"],): r for r in matrix if r["block"] == "main"}
        names = {"norm": "Norm rule", "cosine": "Cosine rule", "multi-krum": "Multi-Krum",
                 "trimmed-mean": "Trimmed mean", "std-dagmm": "STD-DAGMM"}
        for d in DETECTORS:
            rows = [r for r in naive if r["detector"] == d]
            pairs = [(r, honest.get(key(r) + (d,))) for r in rows]
            f_n = sum(r["outcome"] == "flagged" for r, _ in pairs)
            i_n = sum(r["outcome"] == "inverted" for r, _ in pairs)
            c_n = sum(int(num(r["confirmed"]) or 0) for r, _ in pairs)
            f_h = sum(1 for _, h in pairs if h and h["outcome"] == "flagged")
            i_h = sum(1 for _, h in pairs if h and h["outcome"] == "inverted")
            c_h = sum(int(num(h["confirmed"]) or 0) for _, h in pairs if h)
            riders = sum(int(num(r["riders"]) or 0) for r, _ in pairs)
            lines.append(f"{names[d]} & {f_n}/{len(pairs)} & {i_n} & {c_n}/{riders} & "
                         f"{f_h}/{len(pairs)} & {i_h} & {c_h}/{riders} \\\\")
        (DEST / "sizing_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # H3 honest probability sweep (seed 42).
    conf42 = defaultdict(dict)
    for r in matrix:
        if r["block"] in ("main", "sweep") and r["behavior"] == "H3" and not r["enforce"]:
            conf42[r["run_id"]][r["detector"]] = int(num(r["confirmed"]) or 0)
    lines = []
    for r in sorted((r for r in runs if r["behavior"] == "H3" and r["seed"] == "42" and r["block"] in ("main", "sweep")
                     and r["split"] == "a0.5"), key=lambda r: (r["dataset"] != "fashion-mnist", r["run_id"])):
        p = r["run_id"].split("h3-p-")[1] if "h3-p-" in r["run_id"] else "0.25"
        ds = "FMNIST" if r["dataset"] == "fashion-mnist" else "CIFAR"
        c = conf42[r["run_id"]]
        gap = 100 * num(r["gap_vs_oracle"])
        lines.append((ds, float(p), f"{ds} & {p} & {num(r['effort']):.2f} & {gap:+.2f} & "
                      + " & ".join(str(c.get(d, 0)) for d in DETECTORS) + r" \\"))
    lines.sort()
    (DEST / "h3_table.tex").write_text("\n".join(l for *_, l in lines).replace("+-", "-").replace(" -", " $-$") + "\n",
                                       encoding="utf-8")

    # Test-loss curves for the replay figure.
    curves = Path("analysis/out/curves")
    if curves.exists():
        for path in sorted(curves.glob("*.csv")):
            rows = read(path)
            with (DEST / f"loss-{path.stem}.dat").open("w", encoding="utf-8") as f:
                f.write("round accuracy loss\n")
                for r in rows:
                    loss = r["loss"] if r["loss"] != "nan" else "nan"
                    f.write(f"{r['round']} {r['accuracy']} {loss}\n")

    print(f"outcomes {dict(tally)} of {total}; all seeds agree on {agree}; never confirmed: {never}; "
          f"collapsed: {sorted(collapsed)}")


if __name__ == "__main__":
    main()
