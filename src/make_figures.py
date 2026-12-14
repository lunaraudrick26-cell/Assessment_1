"""Result figures (single-column width, 300 dpi). Colours: validated categorical
slots 1-3 (blue, orange, aqua) in fixed order; markers + line styles give secondary encoding."""
import json, os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
from rbai.data import RESULTS, CAR_CLASSES

FIG = os.path.join(RESULTS, "figures")
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"], "font.size": 7.5, "axes.edgecolor": TXT2, "axes.labelcolor": TXT,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
    "axes.titlesize": 8, "axes.titleweight": "bold", "lines.linewidth": 1.6,
})
W = 3.35  # inches, one column of a two-column A4 page


def learning_curve():
    df = pd.read_csv(os.path.join(RESULTS, "e2_learning_curve_raw.csv"))
    g = df.groupby("n_train")
    n = g.size().index.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.05), sharex=True)
    for ax, met, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")]:
        m, s = g[f"PRISM_{met}"].mean(), g[f"PRISM_{met}"].std()
        ax.fill_between(n, m - s, m + s, color=ORANGE, alpha=0.18, lw=0)
        ax.plot(n, m, color=ORANGE, marker="o", ms=3, label="PRISM (System B)")
        es = g[f"ES_{met}"].mean()
        ax.plot(n, es, color=BLUE, ls="--", label="Expert system (System A)")
        ax.set_xscale("log"); ax.set_title(title, loc="left")
        ax.set_xlabel("Training instances (log)")
        ax.set_ylim(0.25 if met == "macro_f1" else 0.65, 1.0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc="upper center", ncol=2, fontsize=6.5, handlelength=2.2,
               bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, w_pad=0.8, rect=(0, 0, 1, 0.9))
    fig.savefig(os.path.join(FIG, "fig1_learning_curve.png"), dpi=300); plt.close(fig)


def noise():
    df = pd.read_csv(os.path.join(RESULTS, "e3_noise_raw.csv"))
    g = df.groupby("noise_rate"); r = 100 * g.size().index.to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.85), sharex=True)
    for ax, met, title in [(axes[0], "accuracy", "Accuracy"), (axes[1], "macro_f1", "Macro-F1")]:
        ax.plot(r, g[f"ES_{met}"].mean(), color=BLUE, ls="--", label="Expert system")
        ax.plot(r, g[f"PRISM_{met}"].mean(), color=ORANGE, marker="o", ms=3, label="PRISM")
        ax.plot(r, g[f"PRISM_pruned_{met}"].mean(), color=AQUA, marker="s", ms=3, label="PRISM, pre-pruned")
        ax.set_title(title, loc="left"); ax.set_xlabel("Training labels flipped (%)")
        ax.set_ylim(0.35 if met == "macro_f1" else 0.55, 1.0)
    axes[0].legend(loc="lower left", fontsize=6.3, handlelength=1.8)
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig2_label_noise.png"), dpi=300); plt.close(fig)


def confusion():
    info = json.load(open(os.path.join(RESULTS, "e1_tests_complexity.json")))
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.9))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_seq", ["#ffffff", "#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"])
    for ax, key, title in [(axes[0], "ES", "A: Expert system"), (axes[1], "PRISM", "B: PRISM")]:
        cm = np.array(info["confusion"][key], float)
        cmn = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100 * cmn[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if cmn[i, j] > 0.55 else TXT)
        ax.set_xticks(range(4), CAR_CLASSES, fontsize=6.3); ax.set_yticks(range(4), CAR_CLASSES, fontsize=6.3)
        ax.set_xlabel("Predicted"); ax.grid(False); ax.set_title(title, loc="left")
        for s in ax.spines.values(): s.set_visible(False)
    axes[0].set_ylabel("True class")
    fig.tight_layout(pad=0.4, w_pad=0.8)
    fig.savefig(os.path.join(FIG, "fig3_confusion.png"), dpi=300); plt.close(fig)


if __name__ == "__main__":
    learning_curve(); noise(); confusion(); print("figures written to", FIG)
