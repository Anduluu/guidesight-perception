"""Draw docs/img/front-signals.png from the committed predictions.

    python -m docs.make_chart
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation.data import front_lights as labelled
from evaluation.front_lights import found

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = [(False, "Full frame only", "#257de0"), (True, "With second look", "#f47230")]
MODELS = [("coco", "Original model"), ("walk", "Fine-tuned model")]


def main():
    total = len(labelled())
    plt.rcParams.update({"font.family": ["Inter"], "font.size": 11})
    figure, axes = plt.subplots(figsize=(8, 3.6), dpi=200)
    for row, (model, _) in enumerate(MODELS):
        for offset, (roi, label, colour) in zip((-0.17, 0.17), SERIES, strict=True):
            count = found(model, roi, 0.5)
            axes.barh(row + offset, count, height=0.31, color=colour,
                      label=label if row == 0 else None)
            axes.annotate(str(count), (count, row + offset), xytext=(7, 0),
                          textcoords="offset points", va="center", color=INK)
    axes.set_yticks(range(len(MODELS)), [name for _, name in MODELS], color=INK)
    axes.invert_yaxis()
    axes.set(xlim=(0, total), xticks=[0, 5, 10, 15, 20, 25, 30])
    axes.set_xlabel(f"Signals found, of {total}", color=MUTED, labelpad=8)
    axes.tick_params(axis="x", colors=MUTED)
    axes.tick_params(length=0)
    axes.grid(axis="x", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    figure.suptitle("The second look finds more signals; fine-tuning does not",
                    x=0.02, ha="left", color=INK, fontweight="semibold", fontsize=13)
    figure.legend(loc="upper left", bbox_to_anchor=(0.008, 0.92), ncols=2, frameon=False,
                  labelcolor=INK, handlelength=0.9, handleheight=0.9)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(Path(__file__).parent / "img" / "front-signals.png")


if __name__ == "__main__":
    main()
