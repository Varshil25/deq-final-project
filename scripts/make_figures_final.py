"""Figure for the final report: the two tasks side by side."""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "figure.dpi": 150,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, GREEN, GREY = "#0173B2", "#029E73", "#555555"


def main():
    mn = json.load(open(ROOT / "results" / "gradient_comparison.json"))["methods"]
    cf = json.load(open(ROOT / "results" / "cifar_comparison.json"))["methods"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 1.62))

    # (a) how much accuracy is lost as the gradient drifts from exact
    for data, acc_key, keys, colour, marker, name in [
        (mn, lambda v: v["history"][-1]["test_acc"],
         ["jacobian_free", "neumann_k1", "neumann_k3", "neumann_k5", "exact"],
         BLUE, "o", "MNIST (fully connected)"),
        (cf, lambda v: v["final_acc"],
         ["jacobian_free", "neumann_k1", "neumann_k3", "exact"],
         GREEN, "s", "CIFAR-10 (convolutional)"),
    ]:
        base = acc_key(data["exact"])
        xs = [data[k]["grad_cosine_vs_exact"] for k in keys]
        ys = [100 * (base - acc_key(data[k])) for k in keys]
        order = np.argsort(xs)
        ax1.plot(np.array(xs)[order], np.array(ys)[order], marker=marker,
                 color=colour, label=name, markersize=4)
    ax1.axhline(0, color=GREY, lw=0.8, ls="-.")
    ax1.set_xlabel("Cosine similarity to exact gradient")
    ax1.set_ylabel("Accuracy lost vs exact\n(percentage points)")
    ax1.set_title("(a) Cost of an approximate gradient", loc="left", fontweight="bold")
    ax1.legend(frameon=False, loc="upper right")
    ax1.invert_xaxis()

    # (b) activation memory, the claim the DEQ is built on
    labels = ["MNIST\n(width 128)", "CIFAR-10\n(32 ch, 32x32)"]
    unrolled = [7.4, cf["unrolled_K12"]["saved_activation_mb"]]
    deq = [3.0, cf["exact"]["saved_activation_mb"]]
    xpos = np.arange(2); w = 0.34
    b1 = ax2.bar(xpos - w/2, unrolled, w, color=GREY, label="Unrolled")
    b2 = ax2.bar(xpos + w/2, deq, w, color=BLUE, label="DEQ (implicit)")
    ax2.set_yscale("log")
    ax2.set_xticks(xpos); ax2.set_xticklabels(labels)
    ax2.set_ylabel("Activation memory (MB, log)")
    ax2.set_title("(b) Memory", loc="left", fontweight="bold")
    ax2.legend(frameon=False, loc="upper left")
    ax2.set_ylim(1, 5000)
    for bars in (b1, b2):
        for bar in bars:
            ax2.annotate(f"{bar.get_height():.0f}" if bar.get_height() >= 10
                         else f"{bar.get_height():.1f}",
                         (bar.get_x() + bar.get_width()/2, bar.get_height()),
                         xytext=(0, 2), textcoords="offset points",
                         ha="center", fontsize=6.5)
    for i, (u, d) in enumerate(zip(unrolled, deq)):
        ax2.annotate(f"{u/d:.1f}x", (i, max(u, d)), xytext=(0, 16),
                     textcoords="offset points", ha="center", fontsize=7,
                     fontweight="bold", color=BLUE)

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "final.pdf"); fig.savefig(FIG / "final.png", dpi=200)
    print("written", FIG / "final.pdf")


if __name__ == "__main__":
    main()
