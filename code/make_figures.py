"""
PAI final project: figures for the writeup.

Figure 1: calibration on the locked test set (model 1 and model 3).
Figure 2: share of port-month outcomes that grew, by period.

Needs: training_yoy.csv, test_yoy.csv, test_predictions.csv in the same folder.
Saves fig1_calibration.png and fig2_growth_by_period.png.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
SERIES_1 = "#257de0"   # model 3 (main)
SERIES_2 = "#f47230"   # model 1 (guess)

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
})


def bins_of(p, y, n_bins=5):
    edges = np.linspace(0, 1, n_bins + 1)
    which = np.clip(np.digitize(p, edges) - 1, 0, n_bins - 1)
    pts = []
    for b in range(n_bins):
        mask = which == b
        if mask.any():
            pts.append((p[mask].mean(), y[mask].mean(), int(mask.sum())))
    return np.array(pts)


def figure_calibration():
    t = pd.read_csv("test_predictions.csv")
    y = t["grew"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(4.2, 2.45), dpi=200)
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--", zorder=1)
    ax.text(0.80, 0.70, "perfectly\ncalibrated", color=TEXT_2, fontsize=8,
            rotation=38, ha="center", va="center")
    for col, color, marker, label in [
        ("model3_chance", SERIES_1, "o", "Model 3 (main)"),
        ("model1_chance", SERIES_2, "s", "Model 1 (guess)"),
    ]:
        pts = bins_of(t[col].to_numpy(), y)
        ax.plot(pts[:, 0], pts[:, 1], color=color, lw=2, zorder=2)
        ax.scatter(pts[:, 0], pts[:, 1], s=pts[:, 2] * 1.2 + 20, color=color,
                   marker=marker, edgecolor="white", linewidth=2, zorder=3,
                   label=label)
    ax.set_xlim(0.2, 0.9)
    ax.set_ylim(0.2, 1.0)
    ax.set_xlabel("Predicted chance of growth")
    ax.set_ylabel("Share that actually grew")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.set_title("Both models were underconfident on the test year",
                 fontsize=9.5, loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig("fig1_calibration.png")
    plt.close(fig)


def figure_growth_by_period():
    tr = pd.read_csv("training_yoy.csv")
    te = pd.read_csv("test_yoy.csv")
    t = pd.read_csv("test_predictions.csv")
    rows = [
        ("2024\n(training)", tr[tr["year"] == 2024]["grew"].mean()),
        ("Jan–Sep 2025\n(training)", tr[tr["year"] == 2025]["grew"].mean()),
        ("Oct 2025–Sep 2026\n(locked test)", te["grew"].mean()),
    ]
    expected = (t["model1_chance"].mean() + t["model3_chance"].mean()) / 2
    fig, ax = plt.subplots(figsize=(4.2, 2.45), dpi=200)
    x = np.arange(len(rows))
    vals = [v for _, v in rows]
    ax.bar(x, vals, width=0.6, color=SERIES_1, zorder=2)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.02, f"{v:.0%}", ha="center", va="bottom",
                fontsize=9, color=TEXT)
    ax.axhline(expected, color=TEXT_2, lw=1, ls="--", zorder=3)
    ax.text(1.0, expected + 0.03, f"Both models expected about {expected:.0%}",
            ha="center", va="bottom", fontsize=8, color=TEXT_2,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
    ax.set_xticks(x)
    ax.set_xticklabels([r for r, _ in rows], fontsize=8)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.set_ylabel("Port-months that grew year on year")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_title("Growth swung sharply between years", fontsize=9.5,
                 loc="left", color=TEXT)
    fig.tight_layout()
    fig.savefig("fig2_growth_by_period.png")
    plt.close(fig)


if __name__ == "__main__":
    figure_calibration()
    figure_growth_by_period()
    print("Saved fig1_calibration.png and fig2_growth_by_period.png")
