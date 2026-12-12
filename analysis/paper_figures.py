"""Draws the paper's data figures into paper/figures/*.pdf with matplotlib.

Run after analysis/summarize.py and analysis/paper_tables.py:
    python analysis/paper_figures.py
Colours follow the validated reference palette of the dataviz method (light mode):
categorical slots in fixed order, a one-hue blue ramp for magnitude, and a blue/red
diverging pair around a grey midpoint. Every colour also has a second encoding
(marker shape, position or a printed value), so no figure depends on colour alone.
"""
import csv
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402

OUT = Path("analysis/out")
NAIVE = Path("analysis/out_global")
FIGS = Path("paper/figures")
GRID = ("main", "repeat", "seeds")
CHANCE = 0.15

COLUMN, PAGE = 3.5, 7.16  # IEEE column and text width, inches
INK, INK2, GRIDC = "#191919", "#666666", "#e6e6e6"
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17", "#ec4647"]
BLUE_RAMP = ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING = LinearSegmentedColormap.from_list("bluered", ["#1757ac", "#84b9f3", "#efefef", "#f08a8b", "#b3261e"])

SETTINGS = [("fashion-mnist", "iid"), ("fashion-mnist", "a0.5"), ("cifar10", "iid"), ("cifar10", "a0.5")]
SETTING_NAMES = ["FMNIST IID", "FMNIST non-IID", "CIFAR IID", "CIFAR non-IID"]
ATTACKS = ["L1", "L2", "L3", "R1", "R2", "N1", "N3", "LL", "H1", "H2", "H3", "S1", "S2"]
ATTACK_NAMES = {"L1": "L1 zero", "L2": "L2 random", "L3": "L3 scaled delta", "R1": "R1 replay",
                "R2": "R2 momentum", "N1": "N1 even noise", "N3": "N3 profile noise", "LL": "LL last layer",
                "H1": "H1 synthetic data", "H2": "H2 mimicry", "H3": "H3 intermittent", "S1": "S1 weak device",
                "S2": "S2 copying"}
DETECTORS = ["norm", "cosine", "multi-krum", "trimmed-mean", "std-dagmm"]
DET_NAMES = {"norm": "Norm", "cosine": "Cosine", "multi-krum": "Multi-Krum", "trimmed-mean": "Trimmed mean",
             "std-dagmm": "STD-DAGMM"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": "#b3b3b3", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "grid.color": GRIDC, "grid.linewidth": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})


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


def combine(seen):
    """Outcome of a cell over seeds: the majority outcome, or "mixed" when the most
    frequent outcomes tie."""
    ranked = Counter(seen).most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return "mixed", ranked[0][1]
    return ranked[0]


def load():
    runs = read(OUT / "effort_accuracy.csv")
    matrix = read(OUT / "detector_matrix.csv")
    collapsed = {r["run_id"] for r in runs if num(r["accuracy"]) is not None and num(r["accuracy"]) < CHANCE}
    outcomes, confirm = defaultdict(list), defaultdict(lambda: [0, 0])
    for r in matrix:
        if r["block"] not in GRID or r["enforce"]:
            continue
        k = key(r) + (r["detector"],)
        if r["run_id"] not in collapsed and r["outcome"] in ("flagged", "separable-unflagged", "inverted", "evaded"):
            outcomes[k].append(r["outcome"])
        if num(r["confirmed"]) is not None:
            confirm[k][0] += int(num(r["confirmed"]))
            confirm[k][1] += int(num(r["riders"]))
    by = defaultdict(list)
    for r in runs:
        if r["block"] in GRID and not r["enforce"] and r["run_id"] not in collapsed:
            by[key(r)].append(r)
    return runs, matrix, collapsed, outcomes, confirm, by


def mean_of(rows, field, scale=1.0):
    vals = [num(r[field]) for r in rows if num(r[field]) is not None]
    return scale * statistics.mean(vals) if vals else float("nan")


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    Path("paper/build").mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(Path("paper/build") / f"{name}.png", dpi=200)
    plt.close(fig)


# --- Figure: attack profile (effort, detection, damage) ---------------------------
def attack_profile(confirm, by):
    rows = ATTACKS[::-1]
    y = range(len(rows))
    fig, axes = plt.subplots(1, 3, figsize=(PAGE, 2.25), sharey=True,
                             gridspec_kw={"width_ratios": [1.15, 1.25, 1.15], "wspace": 0.08})
    # (a) effort
    ax = axes[0]
    eff = [statistics.mean(mean_of(by[(d, s, a)], "effort") for d, s in SETTINGS) for a in rows]
    ax.hlines(list(y), 0.004, eff, color="#cce3fd", lw=2.2)
    ax.scatter(eff, list(y), s=22, color=SLOTS[0], zorder=3, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(0.004, 12)
    ax.axvline(1, color=INK2, lw=0.7, ls=(0, (3, 2)))
    ax.text(1.12, len(rows) - 0.55, "honest\nclient", fontsize=6.5, color=INK2, va="top")
    ax.set_xticks([0.01, 0.1, 1, 10])
    ax.set_xticklabels(["1%", "10%", "100%", "10×"])
    ax.minorticks_off()
    for yi, e in zip(y, eff):
        ax.text(e * 1.25, yi, f"{100 * e:.1f}%" if e < 1 else f"{e:.1f}×", va="center", fontsize=6.3, color=INK2)
    ax.set_yticks(list(y))
    ax.set_yticklabels([ATTACK_NAMES[a] for a in rows])
    ax.set_xlabel("Effort (compute vs. honest training)")
    ax.set_title("(a) Cost to the attacker", loc="left", color=INK)
    ax.tick_params(axis="y", length=0)
    # (b) detection: best defense's confirmation rate per setting
    ax = axes[1]
    cmap = ListedColormap(BLUE_RAMP)
    for j, (d, s) in enumerate(SETTINGS):
        for yi, a in zip(y, rows):
            rate = max(confirm[(d, s, a, det)][0] / max(confirm[(d, s, a, det)][1], 1) for det in DETECTORS)
            colour = cmap(min(int(rate * (len(BLUE_RAMP) - 1) + 0.5), len(BLUE_RAMP) - 1))
            ax.add_patch(plt.Rectangle((j - 0.46, yi - 0.42), 0.92, 0.84, color=colour, lw=0))
            label = f"{100 * rate:.0f}"
            ax.text(j, yi, label, ha="center", va="center", fontsize=6.3,
                    color="white" if rate > 0.55 else (INK2 if rate == 0 else INK))
    ax.set_xlim(-0.55, 3.55)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["FMNIST\nIID", "FMNIST\nnon-IID", "CIFAR\nIID", "CIFAR\nnon-IID"], fontsize=6.6)
    ax.tick_params(axis="both", length=0)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    ax.set_title("(b) Confirmed by the best defense (%)", loc="left", color=INK)
    # (c) damage
    ax = axes[2]
    gaps = [[mean_of(by[(d, s, a)], "gap_vs_oracle", 100) for d, s in SETTINGS] for a in rows]
    mean_gap = [statistics.mean(g) for g in gaps]
    lo = [min(g) for g in gaps]
    hi = [max(g) for g in gaps]
    ax.axvline(0, color=INK2, lw=0.7)
    ax.hlines(list(y), lo, hi, color="#d9d9d9", lw=2.2)
    colours = [DIVERGING(0.5 + max(-0.5, min(0.5, g / 4))) for g in mean_gap]
    ax.scatter(mean_gap, list(y), s=24, c=colours, edgecolor=INK2, linewidth=0.5, zorder=3)
    ax.set_xlim(-2.6, 2.6)
    ax.set_xlabel("Accuracy gap to oracle (pp)")
    ax.set_title("(c) Damage to the model", loc="left", color=INK)
    ax.text(0.02, 1.0, "← raises accuracy", transform=ax.transAxes, fontsize=6.3, color="#1757ac", va="top")
    ax.text(0.98, 1.0, "lowers accuracy →", transform=ax.transAxes, fontsize=6.3, color="#b3261e", va="top",
            ha="right")
    ax.tick_params(axis="y", length=0)
    for a_ in axes:
        a_.set_ylim(-0.6, len(rows) + 0.1)
    # group separators: no data / lazy
    for a_ in axes:
        a_.axhline(2.5, color=GRIDC, lw=0.8)
    save(fig, "attack_profile")


# --- Figure: per-round outcome heatmaps -------------------------------------------
def outcome_heatmaps(outcomes):
    order = ["inverted", "evaded", "separable-unflagged", "flagged"]
    colours = ["#84b9f3", "#efefef", "#f6b39a", "#d64545"]
    labels = ["Inverted", "Evaded", "Separable, unflagged", "Flagged"]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.55), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (d, s), title in zip(axes, SETTINGS, SETTING_NAMES):
        for i, a in enumerate(ATTACKS):
            for j, det in enumerate(DETECTORS):
                seen = outcomes[(d, s, a, det)]
                top, n = Counter(seen).most_common(1)[0]
                ax.add_patch(plt.Rectangle((j - 0.47, i - 0.45), 0.94, 0.9, color=colours[order.index(top)], lw=0))
                if n < len(seen):
                    ax.plot(j + 0.3, i - 0.25, marker="o", ms=1.6, color=INK, lw=0)
        ax.set_xlim(-0.55, 4.55)
        ax.set_ylim(len(ATTACKS) - 0.5, -0.5)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Norm", "Cos", "MKrum", "TMean", "DAGMM"], rotation=45, ha="right", fontsize=6.5)
        ax.set_title(title, color=INK)
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(ATTACKS)))
    axes[0].set_yticklabels(ATTACKS)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours]
    fig.legend(handles[::-1], labels[::-1], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.1, columnspacing=1.4)
    save(fig, "outcome_heatmaps")


# --- Figure: detection heatmaps (per-round outcome colour + confirmed count) -------
def detection_heatmaps(outcomes, confirm):
    order = ["inverted", "evaded", "separable-unflagged", "flagged", "mixed"]
    colours = ["#b6d5f8", "#f2f2f2", "#f8c9b4", "#d64545", "white"]
    labels = ["Inverted", "Evaded", "Separable, unflagged", "Flagged", "Mixed (seeds tie)"]
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.05), sharey=True, gridspec_kw={"wspace": 0.05})
    for ax, (d, s), title in zip(axes, SETTINGS, SETTING_NAMES):
        for i, a in enumerate(ATTACKS):
            for j, det in enumerate(DETECTORS):
                seen = outcomes[(d, s, a, det)]
                top, n = combine(seen)
                k = order.index(top)
                if top == "mixed":
                    # Seeds tie: no majority outcome. Hatched, not coloured as any class.
                    ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, facecolor="white",
                                               edgecolor="#9a9a9a", hatch="//////", lw=0.4))
                else:
                    ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, color=colours[k], lw=0))
                c = confirm[(d, s, a, det)][0]
                # Every count is printed. Zeros are small and light, so no cell looks empty
                # and the non-zero counts still stand out.
                if c:
                    ax.text(j, i + 0.02, str(c), ha="center", va="center", fontsize=5.8,
                            color="white" if k == 3 else INK)
                else:
                    ax.text(j, i + 0.02, "0", ha="center", va="center", fontsize=4.8,
                            color="#f6c9c9" if k == 3 else "#8c8c8c")
                if n < len(seen):
                    ax.plot(j + 0.36, i - 0.28, marker="o", ms=1.3, color=INK, lw=0)
        ax.set_xlim(-0.55, 4.55)
        ax.set_ylim(len(ATTACKS) - 0.5, -0.5)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Nm", "Cs", "MK", "TM", "DG"], fontsize=6.5)
        ax.set_title(title, color=INK, pad=3)
        ax.tick_params(length=0, pad=1.5)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(ATTACKS)))
    axes[0].set_yticklabels(ATTACKS, fontsize=6.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours[:4]][::-1] + \
        [plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#9a9a9a", hatch="//////", lw=0.4)]
    fig.legend(handles, labels[:4][::-1] + [labels[4]], loc="upper center", ncol=5, bbox_to_anchor=(0.40, 0.02),
               handlelength=1.0, columnspacing=1.0)
    fig.text(0.76, -0.035, "number: free riders confirmed (of 30)", fontsize=7, color=INK2, va="center")
    save(fig, "detection_heatmaps")


# --- Figure: confirmation heatmaps --------------------------------------------------
def confirm_heatmaps(confirm):
    cmap = LinearSegmentedColormap.from_list("blues", BLUE_RAMP)
    fig, axes = plt.subplots(1, 4, figsize=(PAGE, 2.55), sharey=True, gridspec_kw={"wspace": 0.06})
    for ax, (d, s), title in zip(axes, SETTINGS, SETTING_NAMES):
        grid = [[confirm[(d, s, a, det)][0] / max(confirm[(d, s, a, det)][1], 1) for det in DETECTORS]
                for a in ATTACKS]
        ax.imshow(grid, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, row in enumerate(grid):
            for j, v in enumerate(row):
                c = confirm[(d, s, ATTACKS[i], DETECTORS[j])][0]
                ax.text(j, i, "·" if c == 0 else str(c), ha="center", va="center", fontsize=6.2,
                        color="white" if v > 0.55 else (INK2 if c == 0 else INK))
        ax.set_xticks(range(5))
        ax.set_xticklabels(["Norm", "Cos", "MKrum", "TMean", "DAGMM"], rotation=45, ha="right", fontsize=6.5)
        ax.set_title(title, color=INK)
        ax.tick_params(length=0)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.set_xticks([x + 0.5 for x in range(4)], minor=True)
        ax.set_yticks([y + 0.5 for y in range(12)], minor=True)
        ax.grid(which="minor", color="white", lw=1.2)
        ax.tick_params(which="minor", length=0)
    axes[0].set_yticks(range(len(ATTACKS)))
    axes[0].set_yticklabels(ATTACKS)
    save(fig, "confirm_heatmaps")


# --- Figure: naive vs honest sizing -------------------------------------------------
def sizing_bars(matrix):
    """Confirmed free riders under global and honest sizing, one seed.

    Three panels: the five attacks whose two versions differ only in size, then H1 and
    H3, whose construction also changed between the two versions (Section IV-G).
    """
    if not (NAIVE / "detector_matrix.csv").exists():
        return
    naive = [r for r in read(NAIVE / "detector_matrix.csv") if r["block"] == "main"]
    honest = {key(r) + (r["detector"],): r for r in matrix if r["block"] == "main"}
    panels = [("(a) R1, N1, N3, LL, H2", {"R1", "N1", "N3", "LL", "H2"}), ("(b) H1", {"H1"}), ("(c) H3", {"H3"})]
    fig, axes = plt.subplots(1, 3, figsize=(COLUMN, 1.45), sharey=True,
                             gridspec_kw={"wspace": 0.18, "width_ratios": [1.25, 1, 1]})
    y = list(range(len(DETECTORS)))[::-1]
    for ax, (title, members) in zip(axes, panels):
        for yi, det in zip(y, DETECTORS):
            rows = [r for r in naive if r["detector"] == det and r["behavior"] in members]
            riders = sum(int(num(r["riders"]) or 0) for r in rows)
            n_conf = sum(int(num(r["confirmed"]) or 0) for r in rows)
            h_conf = sum(int(num(honest[key(r) + (det,)]["confirmed"]) or 0)
                         for r in rows if key(r) + (det,) in honest)
            g, h = 100 * n_conf / riders, 100 * h_conf / riders
            ax.plot([g, h], [yi, yi], color="#d9d9d9", lw=2, zorder=1)
            ax.scatter(g, yi, s=24, color=SLOTS[1], marker="D", edgecolor="white", lw=0.5, zorder=3)
            ax.scatter(h, yi, s=22, color=SLOTS[0], marker="o", edgecolor="white", lw=0.5, zorder=4)
        ax.set_title(title, color=INK, fontsize=7.5)
        ax.set_xlim(-8, 108)
        ax.set_xticks([0, 50, 100])
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DET_NAMES[d] for d in DETECTORS])
    fig.supxlabel("Free riders confirmed (%)", fontsize=8, y=-0.1)
    handles = [plt.Line2D([], [], marker="D", color=SLOTS[1], lw=0, ms=4.2),
               plt.Line2D([], [], marker="o", color=SLOTS[0], lw=0, ms=4.5)]
    fig.legend(handles, [r"global sizing, $\|g_t\|$", "honest sizing"], loc="lower center", ncol=2,
               bbox_to_anchor=(0.55, 0.98), handletextpad=0.2)
    save(fig, "sizing_bars")


# --- Figure: IID vs non-IID ----------------------------------------------------------
def iid_dumbbell(confirm):
    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.4), sharey=True, gridspec_kw={"wspace": 0.12})
    y = list(range(len(DETECTORS)))[::-1]
    for ax, ds, title in zip(axes, ("fashion-mnist", "cifar10"), ("Fashion-MNIST", "CIFAR-10")):
        for yi, det in zip(y, DETECTORS):
            vals = []
            for split in ("iid", "a0.5"):
                c = sum(confirm[(ds, split, a, det)][0] for a in ATTACKS)
                n = sum(confirm[(ds, split, a, det)][1] for a in ATTACKS)
                vals.append(100 * c / n)
            ax.plot(vals, [yi, yi], color="#d9d9d9", lw=2, zorder=1)
            ax.scatter(vals[0], yi, s=22, color=SLOTS[0], zorder=3, marker="o", edgecolor="white", lw=0.5)
            ax.scatter(vals[1], yi, s=24, color=SLOTS[1], zorder=3, marker="D", edgecolor="white", lw=0.5)
        ax.set_title(title, color=INK)
        ax.set_xlim(-3, 72)
        ax.set_xticks([0, 20, 40, 60])
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([DET_NAMES[d] for d in DETECTORS])
    fig.supxlabel("Free riders confirmed, all attacks (%)", fontsize=8, y=-0.1)
    handles = [plt.Line2D([], [], marker="o", color=SLOTS[0], lw=0, ms=4.5),
               plt.Line2D([], [], marker="D", color=SLOTS[1], lw=0, ms=4.2)]
    fig.legend(handles, ["IID", "non-IID"], loc="lower center", ncol=2, bbox_to_anchor=(0.55, 0.98),
               handletextpad=0.2)
    save(fig, "iid_dumbbell")


# --- Figure: H3 trade-off -------------------------------------------------------------
def h3_tradeoff(runs, matrix):
    conf = defaultdict(int)
    for r in matrix:
        if r["block"] in ("main", "sweep") and r["behavior"] in ("H3", "R1") and r["seed"] == "42" and not r["enforce"]:
            conf[r["run_id"]] = max(conf[r["run_id"]], int(num(r["confirmed"]) or 0))
    fig, ax = plt.subplots(figsize=(COLUMN, 1.45))
    for ds, colour, marker, name in (("fashion-mnist", SLOTS[0], "o", "FMNIST"), ("cifar10", SLOTS[1], "D", "CIFAR")):
        pts = []
        for r in runs:
            if r["dataset"] == ds and r["split"] == "a0.5" and r["seed"] == "42" and r["behavior"] == "H3" \
                    and r["block"] in ("main", "sweep") and "share" not in r["run_id"]:
                pts.append((100 * (1 - num(r["effort"])), conf[r["run_id"]]))
        pts.sort()
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=colour, lw=1.4, marker=marker, ms=4,
                markeredgecolor="white", markeredgewidth=0.5, label=f"H3, {name}")
        r1 = [r for r in runs if r["dataset"] == ds and r["split"] == "a0.5" and r["block"] == "main"
              and r["behavior"] == "R1"][0]
        ax.scatter(100 * (1 - num(r1["effort"])), conf[r1["run_id"]], s=60, marker="*", color=INK,
                   lw=0, zorder=4)
    ax.annotate("R1 replay, both datasets\n(never trains)", xy=(98.4, 0.15), xytext=(66, 7.6), fontsize=6.5, color=INK2,
                arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.6})
    ax.set_xlabel("Work saved (%)")
    ax.set_ylabel("Riders confirmed (of 10)")
    ax.set_xlim(0, 103)
    ax.set_ylim(-0.4, 10.4)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left")
    save(fig, "h3_tradeoff")


# --- Figure: replay loss curves ---------------------------------------------------------
def replay_curves():
    curves = OUT / "curves"
    if not curves.exists():
        return

    def series(name):
        rows = read(curves / f"{name}.csv")
        return [int(r["round"]) for r in rows], [num(r["loss"]) if r["loss"] != "nan" else float("nan") for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(COLUMN, 1.75), gridspec_kw={"wspace": 0.3})
    panels = [
        ("(a) CIFAR-10", [("reference-cifar10-a0.5-honest-s42", "All honest", INK, "-"),
                                   ("main-cifar10-a0.5-N1-s42", "N1, S2", "#9c9c9c", "-"),
                                   ("main-cifar10-a0.5-S2-s42", None, "#9c9c9c", (0, (3, 1.5))),
                                   ("main-cifar10-a0.5-R1-s42", "R1", SLOTS[1], "-"),
                                   ("main-cifar10-a0.5-H3-s42", "H3", SLOTS[0], "-")]),
        ("(b) Fashion-MNIST", [("reference-fashion-mnist-a0.5-honest-s42", "All honest", INK, "-"),
                                        ("main-fashion-mnist-a0.5-R1-s42", "R1", SLOTS[1], "-")]),
    ]
    for ax, (title, lines) in zip(axes, panels):
        for name, label, colour, style in lines:
            if not (curves / f"{name}.csv").exists():
                continue
            x, loss = series(name)
            ax.plot(x, loss, color=colour, ls=style, lw=1.3 if colour != "#9c9c9c" else 1.0, label=label)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xlabel("Round")
        ax.set_xlim(1, 100)
        ax.set_xticks([1, 50, 100])
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", handlelength=1.4, labelspacing=0.25, borderaxespad=0.1)
    axes[0].set_ylim(0.6, 2.0)
    axes[1].set_ylim(0.25, 1.0)
    axes[0].set_ylabel("Test loss")
    save(fig, "replay_curves")


# --- Figure: share x attack x defense ----------------------------------------------------
def share_defense():
    path = OUT / "sharedef.csv"
    rows = read(path) if path.exists() else []
    if not rows:
        print("share x defense: no runs yet, writing a placeholder")
        fig, ax = plt.subplots(figsize=(PAGE, 1.95))
        ax.text(0.5, 0.5, "share x attack x defense runs pending", ha="center", va="center", color="#c62828")
        ax.set_axis_off()
        save(fig, "share_defense")
        return
    # A grid of printed values: the defenses differ by tenths of a point in most cells,
    # which overlapping lines cannot show. Top row: FedAvg accuracy minus FedAvg without
    # free riders. Other rows: accuracy of the defense minus FedAvg at the same share.
    # All values in accuracy points.
    base = next(num(r["accuracy"]) for r in rows if r["attack"] == "honest" and r["defense"] == "fedavg")
    acc = {(r["attack"], r["defense"], int(r["share"])): num(r["accuracy"]) for r in rows}
    shares = [0, 10, 20, 30, 40, 50]
    attacks = ["L1", "N1", "R1", "H2", "S2"]
    labels = ["FedAvg"] + [DET_NAMES[d] for d in DETECTORS]
    limit = 5.0
    fig, axes = plt.subplots(1, 5, figsize=(PAGE, 1.55), sharey=True, gridspec_kw={"wspace": 0.06})

    def value(a, d, s):
        return acc.get(("honest", d, 0)) if s == 0 else acc.get((a, d, s))

    for ax, a in zip(axes, attacks):
        for j, s in enumerate(shares):
            fed = value(a, "fedavg", s)
            ax.add_patch(plt.Rectangle((j - 0.48, -0.46), 0.96, 0.92, color="#f2f2f2", lw=0))
            change = 100 * (fed - base)
            ax.text(j, 0, "0.0" if abs(change) < 0.05 else f"{change:+.1f}".replace("-", "−"),
                    ha="center", va="center", fontsize=5.6, color=INK)
            for i, d in enumerate(DETECTORS, start=1):
                v = value(a, d, s)
                if v is None:
                    # The run stopped early (R1 at 50% under the norm rule: the detector
                    # failed on non-finite updates in round 9), so it has no final accuracy.
                    colour, text, ink = "#7a7a7a", "stop.", "white"
                else:
                    diff = 100 * (v - fed)
                    colour = DIVERGING(0.5 - 0.5 * max(-limit, min(limit, diff)) / limit)
                    if abs(diff) < 0.05:
                        text = "0.0"
                    else:
                        text = (f"{diff:+.1f}" if abs(diff) < 9.95 else f"{diff:+.0f}").replace("-", "−")
                    ink = "white" if abs(diff) > 0.6 * limit else INK
                ax.add_patch(plt.Rectangle((j - 0.48, i - 0.46), 0.96, 0.92, color=colour, lw=0))
                ax.text(j, i, text, ha="center", va="center", fontsize=5.6, color=ink)
        ax.axhline(0.5, color="white", lw=2)
        ax.set_xlim(-0.55, len(shares) - 0.45)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xticks(range(len(shares)))
        ax.set_xticklabels([str(s) for s in shares], fontsize=6.5)
        ax.set_title(ATTACK_NAMES[a], color=INK, pad=3)
        ax.tick_params(length=0, pad=1.5)
        for side in ("left", "bottom"):
            ax.spines[side].set_visible(False)
    axes[0].set_yticks(range(len(labels)))
    axes[0].set_yticklabels(labels, fontsize=6.5)
    fig.supxlabel("Free riders (% of clients)", fontsize=8, y=-0.06)
    save(fig, "share_defense")


# --- Figure: replay stability across runs (CIFAR-10 non-IID) ---------------------------
STABILITY_RUNS = {
    "honest": ["reference-cifar10-a0.5-honest-s42", "reference-cifar10-a0.5-honest-s43",
               "reference-cifar10-a0.5-honest-s44"],
    "N1": ["main-cifar10-a0.5-N1-s42", "seeds-cifar10-a0.5-N1-s43", "seeds-cifar10-a0.5-N1-s44"],
    "H3": ["main-cifar10-a0.5-H3-s42", "seeds-cifar10-a0.5-H3-s43", "seeds-cifar10-a0.5-H3-s44"],
    "R1": ["main-cifar10-a0.5-R1-s42", "repeat-cifar10-a0.5-R1-s43", "repeat-cifar10-a0.5-R1-s44"],
}


def stability_strip():
    """Test loss at round 100 of every CIFAR-10 non-IID run of honest, N1, H3 and R1:
    seeds 42-48 and the 200-round run (read at round 100). Diverged runs sit in a
    separate column on the right."""
    curves = OUT / "curves"
    groups = [("honest", "All honest", INK), ("N1", "N1 even noise", "#9c9c9c"),
              ("H3", "H3 intermittent", SLOTS[0]), ("R1", "R1 replay", SLOTS[1])]
    fig, ax = plt.subplots(figsize=(COLUMN, 1.3))
    div_x = 1.62
    for yi, (a, name, colour) in enumerate(groups[::-1]):
        names = STABILITY_RUNS[a] + [f"stability-cifar10-a0.5-{a}-s{s}" for s in range(45, 49)] + \
            [f"stability-cifar10-a0.5-{a}-s42-r200"]
        finals, diverged = [], 0
        for n in names:
            path = curves / f"{n}.csv"
            if not path.exists():
                continue
            loss = {int(r["round"]): num(r["loss"]) for r in read(path)}
            # Diverged as defined in the paper (Section "Training stability"): the test
            # loss became non-finite at or before round 100.
            early = [loss.get(t) for t in range(1, 101)]
            if any(x is None or x != x or abs(x) == float("inf") for x in early):
                diverged += 1
            else:
                finals.append(loss[100])
        jitter = [(-0.12 + 0.24 * k / max(len(finals) - 1, 1)) for k in range(len(finals))]
        ax.scatter(finals, [yi + dj for dj in jitter], s=14, color=colour, edgecolor="white", lw=0.4, zorder=3)
        if diverged:
            ax.scatter([div_x + 0.05 * (k - (diverged - 1) / 2) for k in range(diverged)], [yi] * diverged,
                       s=20, color=colour, marker="x", lw=1.1, zorder=3)
        ax.text(div_x + 0.1, yi, f"{diverged}/{len(finals) + diverged}", va="center", fontsize=6.5, color=INK2)
    ax.axvline(1.5, color="#b3b3b3", lw=0.6, ls=(0, (2, 2)))
    ax.set_yticks(range(len(groups)))
    ax.set_yticklabels([g[1] for g in groups[::-1]])
    ax.set_xlim(0.65, 1.85)
    ax.set_xticks([0.7, 0.9, 1.1, 1.3, div_x])
    ax.set_xticklabels(["0.7", "0.9", "1.1", "1.3", "diverged"])
    ax.set_xlabel("Test loss at round 100")
    ax.tick_params(axis="y", length=0)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    save(fig, "stability_strip")


def main():
    runs, matrix, collapsed, outcomes, confirm, by = load()
    attack_profile(confirm, by)
    detection_heatmaps(outcomes, confirm)
    sizing_bars(matrix)
    iid_dumbbell(confirm)
    h3_tradeoff(runs, matrix)
    replay_curves()
    share_defense()
    stability_strip()
    print("figures written to", FIGS)


if __name__ == "__main__":
    main()
