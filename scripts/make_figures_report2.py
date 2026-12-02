"""Figure for Report II, generated from results/gradient_comparison.json."""
from __future__ import annotations

import json, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
FIG = ROOT / "reports" / "figures"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "lines.linewidth": 1.4, "lines.markersize": 4.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
BLUE, GREEN, ORANGE, GREY = "#0173B2", "#029E73", "#DE8F05", "#555555"


def main():
    m = json.load(open(ROOT / "results" / "gradient_comparison.json"))["methods"]
    acc = lambda k: 100 * m[k]["history"][-1]["test_acc"]
    cos = lambda k: m[k]["grad_cosine_vs_exact"]
    tim = lambda k: m[k]["mean_epoch_time_s"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 2.1))

    # (a) gradient fidelity against Neumann order
    ks = [0, 1, 2, 3, 5]
    keys = ["jacobian_free", "neumann_k1", "neumann_k2", "neumann_k3", "neumann_k5"]
    ax1.plot(ks, [cos(k) for k in keys], marker="o", color=BLUE, zorder=3)
    ax1.axhline(1.0, color=GREY, lw=0.8, ls="-.")
    ax1.text(5, 0.998, "exact", ha="right", va="top", fontsize=6, color=GREY)
    ax1.annotate("Jacobian-free", xy=(0, cos("jacobian_free")), xytext=(6, 2),
                 textcoords="offset points", fontsize=6.5, color=BLUE)
    ax1.set_xlabel("Neumann terms $k$")
    ax1.set_ylabel("Cosine similarity\nto exact gradient")
    ax1.set_title("(a) Gradient fidelity", loc="left", fontweight="bold")
    ax1.set_xticks(ks); ax1.set_ylim(0.75, 1.03)

    # (b) what that fidelity buys: accuracy against wall-clock cost
    pts = [
        ("Unrolled $K{=}20$", tim("unrolled_K20"), acc("unrolled_K20"), ORANGE, "^", (-10, -13)),
        ("Exact",             tim("exact"),        acc("exact"),        BLUE,   "o", (6, 2)),
        ("Neumann $k{=}5$",   tim("neumann_k5"),   acc("neumann_k5"),   GREEN,  "s", (-4, 7)),
        ("Neumann $k{=}1$",   tim("neumann_k1"),   acc("neumann_k1"),   GREEN,  "s", (6, -2)),
        ("Jacobian-free",     tim("jacobian_free"),acc("jacobian_free"),GREY,   "D", (2, -11)),
    ]
    for label, x, y, c, mk, off in pts:
        ax2.scatter([x], [y], color=c, marker=mk, s=28, zorder=3)
        ax2.annotate(label, xy=(x, y), xytext=off, textcoords="offset points",
                     fontsize=6.5, color=c)
    ax2.set_xlabel("Time per epoch (s)")
    ax2.set_ylabel("Test accuracy (%)")
    ax2.set_title("(b) Accuracy against cost", loc="left", fontweight="bold")
    ax2.set_xlim(3.6, 9.0); ax2.set_ylim(96.3, 97.75)

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / "gradients.pdf"); fig.savefig(FIG / "gradients.png", dpi=200)
    print("written", FIG / "gradients.pdf")
    for k in m:
        print(f"  {k:<15} acc {acc(k):.2f}  cos {cos(k):.4f}  "
              f"{tim(k):.1f}s  {m[k]['peak_mem_mb']:.1f}MB")


if __name__ == "__main__":
    main()
