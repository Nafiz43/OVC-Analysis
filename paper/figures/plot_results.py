"""Render manuscript figures from committed results. Run with Python and Matplotlib."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.gridspec import GridSpecFromSubplotSpec

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = ROOT / "survival" / "data"
BLUE = "#204e73"
GRAY = "#a1a7ad"

plt.rcParams.update({
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#1e252b",
    "text.color": "#1e252b",
    "pdf.fonttype": 42,
})


def save(fig, name):
    fig.savefig(HERE / name, metadata={"CreationDate": None})
    plt.close(fig)


def samples(path, group_col, value_col):
    groups = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            groups.setdefault(row[group_col], []).append(float(row[value_col]))
    return groups


def boxplot(ax, groups, labels, colours, horizontal=False):
    boxes = ax.boxplot(
        groups, tick_labels=labels, orientation="horizontal" if horizontal else "vertical",
        patch_artist=True, showfliers=False, widths=.58,
        medianprops={"color": "#101b25", "linewidth": 1.3},
    )
    for box, colour in zip(boxes["boxes"], colours):
        box.set_facecolor(colour)
        box.set_alpha(.55)
    ax.set_axisbelow(True)
    ax.grid(axis="x" if horizontal else "y", color="#e1e5e8", linewidth=.6)


def temporal():
    # These are the recorded bootstrap estimates in research_log.md, lines 32–35.
    fig, ax = plt.subplots(figsize=(6, 2.65), layout="constrained")
    ax.axhline(0, color=GRAY, linestyle="--", linewidth=.9)
    ax.scatter([2019, 2020, 2021, 2023, 2024], [.038, .067, .038, .046, .060],
               color=GRAY, s=33, label="Other cutoffs")
    ax.vlines(2022, .0115, .0701, color=BLUE, linewidth=1.45)
    ax.hlines([.0115, .0701], 2021.91, 2022.09, color=BLUE, linewidth=1.45)
    ax.scatter([2022], [.0397], color=BLUE, s=48, marker="D", label="Primary cutoff")
    ax.set(xlabel="Last year in older corpus", ylabel="AUC gain", ylim=(-.004, .083),
           xticks=list(range(2019, 2025)))
    ax.yaxis.set_major_locator(mticker.MultipleLocator(.02))
    ax.legend(frameon=False, loc="lower right", fontsize=9, ncol=2)
    save(fig, "temporal.pdf")


def expression():
    fig, axes = plt.subplots(1, 3, figsize=(8.1, 2.9), layout="constrained",
                             gridspec_kw={"width_ratios": [1.2, 1, 1]})
    ax = axes[0]
    # The log reports summaries, but the per-rewiring values are absent.
    ax.scatter([.184, .169, .132], [3, 2, 1], color=BLUE, s=28)
    ax.scatter([.117], [0], color=GRAY, s=31, zorder=3)
    ax.plot([.117, .121], [0, 0], color=GRAY, linewidth=1.5, zorder=2)
    ax.scatter([.121], [0], color=GRAY, s=33, marker="|", zorder=3)
    ax.set(yticks=[0, 1, 2, 3], yticklabels=["Rewired", "All pairs", "Prefix excluded", "Observed"],
           xlabel="Mean absolute expression r", xlim=(.106, .193), ylim=(-.55, 3.55))
    ax.set_title("a)  Co-expression", loc="left")
    ax.xaxis.set_major_locator(mticker.MultipleLocator(.02))
    ax.grid(axis="x", color="#e1e5e8", linewidth=.6)
    for i, (axis, suffix, title) in enumerate(zip(
        axes[1:], ["", "_excl1500"], ["b)  Full pool", "c)  After exclusion"]
    )):
        data = samples(DATA / f"ring_vs_random_subtype{suffix}.csv", "set", "score")
        keys = ["rings T1-T3", "random", "random, connectivity-matched"]
        boxplot(axis, [data[key] for key in keys], ["Ring", "Random", "Matched"], [BLUE, GRAY, GRAY])
        axis.set(ylim=(.72, .96))
        axis.yaxis.set_major_locator(mticker.MultipleLocator(.05))
        if not i:
            axis.set_ylabel("Macro AUC")
        axis.set_title(title, loc="left")
    save(fig, "expression.pdf")


def slides():
    fig = plt.figure(figsize=(7.6, 5.8), layout="constrained")
    layout = fig.add_gridspec(1, 2, width_ratios=[1.08, 1])
    ax = fig.add_subplot(layout[0])
    network = samples(DATA / "slides" / "s6_gene_r.csv", "network", "r")["1"]
    groups, labels = [network], ["Network"]
    for number, label in [(4, "Random"), (5, "Connectivity"), (6, "Connectivity + subtype")]:
        data = samples(DATA / "slides" / f"s{number}_gene_r.csv", "network", "r")
        groups.append(data["0"])
        labels.append(label)
    boxplot(ax, groups, labels, [BLUE, GRAY, GRAY, GRAY], horizontal=True)
    ax.invert_yaxis()
    ax.set(xlabel="Out-of-fold expression correlation (r)", xlim=(-.21, .57))
    ax.set_title("a)  Gene-level prediction", loc="left")
    for row, gap in enumerate(["0.080", "0.039", "0.021"], start=2):
        ax.text(.55, row, gap, va="center", ha="right", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3})

    pairs = GridSpecFromSubplotSpec(5, 2, subplot_spec=layout[1], hspace=.08, wspace=.04,
                                   height_ratios=[1, 1, 1, 1, .13])
    for row, subtype in enumerate(["mesenchymal", "immunoreactive", "differentiated", "proliferative"]):
        for col, suffix in enumerate(["", "_FAP"]):
            panel = fig.add_subplot(pairs[row, col])
            panel.imshow(plt.imread(ROOT / "nets" / "img" / f"he_{subtype}{suffix}.jpg"))
            panel.set(xticks=[], yticks=[])
            panel.set_frame_on(False)
            if row == 0:
                panel.set_title(["b)  H&E", "FAP tile score"][col], loc="left")
            if col == 0:
                panel.set_ylabel(subtype.capitalize(), fontsize=9, rotation=90)
    # Endpoints match the overlay ramp in survival/slide_figures.py.
    ramp = LinearSegmentedColormap.from_list("fap", [(0.20, 0.35, 0.85), (1.0, 0.85, 0.10)])
    bar_ax = fig.add_subplot(pairs[4, :])
    bar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=ramp),
                       cax=bar_ax, orientation="horizontal", ticks=[0, 1])
    bar.set_ticklabels(["5th percentile", "95th percentile"])
    bar.set_label("Within-slide FAP score", fontsize=9)
    save(fig, "slides.pdf")


if __name__ == "__main__":
    temporal()
    expression()
    slides()
