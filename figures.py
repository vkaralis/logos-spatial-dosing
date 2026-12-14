"""Generate figures from this run's numerical fields and verified tables."""

import csv
import sys
from decimal import Decimal
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

TEAL, RUST, NAVY = "#117b77", "#b4481b", "#142a47"
SCALE = LinearSegmentedColormap.from_list(
    "exposure", [NAVY, "#1d6176", "#57a99a", "#e2e8b0", "#ffe7a4"]
)
INJURY = LinearSegmentedColormap.from_list("injury", [NAVY, "#218889", "#f9f8ef", "#bd471f"], N=512)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 1.3,
        "axes.titleweight": "bold",
        "axes.titlepad": 8,
        "font.size": 11,
        "axes.titlesize": 12,
        "pdf.fonttype": 42,
    }
)


def save(fig, root, name):
    folder = root / "figures"
    options = {"dpi": 200, "bbox_inches": "tight", "pad_inches": 0.1}
    # Keep the raster resolution while omitting optional PNG chunks and PDF properties.
    fig.savefig(
        folder / f"{name}.png",
        metadata={"Software": None},
        pil_kwargs={"dpi": None},
        **options,
    )
    fig.savefig(
        folder / f"{name}.pdf",
        metadata={"Creator": None, "Producer": None, "CreationDate": None},
        **options,
    )
    plt.close(fig)
    print("Rendered", name)


def heatmap(ax, data, key, label, title, *, horizontal=False):
    # Return from the even extension to [0,pi]. Repeat t=0 at the period.
    x = data["x"][: len(data["x"]) // 2 + 1]
    t = np.r_[data["t"], np.pi]
    field = data[key][: len(x)].T
    field = np.vstack((field, field[:1]))
    if key == "Z_35":
        style = {"cmap": INJURY, "norm": TwoSlopeNorm(vmin=0.60, vcenter=1, vmax=1.06)}
        ticks = [0.60, 0.8, 1, 1.06]
        if field.max() > 1:
            ax.contour(x, t, field, levels=[1], colors="black", linewidths=1.5)
    else:
        ticks = [0, 8, 16] if key == "u" else [0.1, 1, 1.9]
        style = {"cmap": SCALE, "vmin": ticks[0], "vmax": ticks[-1]}
    # Align pixel centers with the nodes used to draw the contour.
    dx, dt = x[1] / 2, t[1] / 2
    im = ax.imshow(
        field,
        aspect="auto",
        origin="lower",
        extent=[-dx, np.pi + dx, -dt, np.pi + dt],
        interpolation="bilinear",
        **style,
    )
    ax.set_xlim(0, np.pi)
    ax.set_ylim(np.pi, 0)
    ax.set_xticks([0, np.pi / 2, np.pi], ["0", r"$\pi/2$", r"$\pi$"])
    ax.set_yticks([0, np.pi / 2, np.pi], ["0", r"$P_{\mathrm{cyc}}/2$", r"$P_{\mathrm{cyc}}$"])
    ax.set_title(f"{label}   {title}", loc="left")
    bar = ax.figure.colorbar(
        im,
        ax=ax,
        ticks=ticks,
        orientation="horizontal" if horizontal else "vertical",
        pad=0.11 if horizontal else 0.04,
        aspect=22 if horizontal else 12,
    )
    bar.outline.set_visible(False)


def histories(root):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.1), layout="constrained")
    for col, tag in enumerate(("1", "3")):
        with np.load(root / "fields" / f"u_{tag}.npz") as data:
            heatmap(axes[0, col], data, "c", "AB"[col], f"Concentration ($u_{tag}$)")
            heatmap(axes[1, col], data, "Z_35", "CD"[col], f"Tissue injury ($u_{tag}$)")
            axes[1, col].set_xlabel(r"Tissue position  $x$")
    for ax in axes[:, 0]:
        ax.set_ylabel("Time")
    save(fig, root, "histories")


def regimen(root):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.55), layout="constrained")
    with np.load(root / "fields" / "u_F.npz") as data:
        heatmap(ax[0], data, "u", "A", r"Local dose rate  $u$", horizontal=True)
        heatmap(ax[1], data, "c", "B", r"Local concentration  $c$", horizontal=True)
    ax[0].set_ylabel("Time")
    save(fig, root, "regimen")


def table(root, name):
    with (root / "tables" / f"{name}.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def thresholds(root):
    trial = table(root, "fixed_crossing")
    crossings = table(root, "crossings")
    f = [float(row["L"]) for row in trial[:2]]
    sparse, even = (
        [float(row["L"]) for row in crossings if row["regimen"] == tag] for tag in ("S", "even")
    )
    # The outer rows use the full-class and single-frequency inequalities.
    # No numerical maximization over all rates is implied.
    intervals = [(0.0842, f[1]), f, sparse, even, (0, 0.26)]
    labels = [
        r"Full class  $\Lambda_U(2)$",
        r"$u_F$  (22 modes)",
        r"$u_S$  (3 modes)",
        r"$u_{\mathrm{even}}$  (10 modes)",
        r"One mode  $\mathcal{A}_1$",
    ]
    fig, ax = plt.subplots(figsize=(9, 3.7))
    fig.subplots_adjust(left=0.245, right=0.735, bottom=0.2, top=0.98)
    ax.set(xlim=(0, 0.27), ylim=(4.5, -0.5), xlabel=r"Recovery strength  $L$")
    ax.set_yticks(range(5), labels)
    ax.set_xticks(np.arange(0, 0.27, 0.05))
    ax.tick_params(axis="y", length=0, pad=10)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color("#92a5af")
    ax.grid(axis="x", color="#d6e1e6", linewidth=1.2)
    for i, (lo, hi) in enumerate(intervals):
        color = "black" if i == 0 else RUST if i == 4 else TEAL
        ax.plot(
            [lo, hi],
            [i, i],
            color=color,
            lw=2.2,
            marker="o" if i in (0, 4) else "|",
            mew=1.6,
            ms=5 if i in (0, 4) else 12,
            mfc="white" if i == 0 else color,
            clip_on=False,
        )
        text = f"({lo:.4f}, {hi:.4f})" if i != 4 else "No gain on [0, 0.26]"
        ax.text(
            1.04,
            i,
            text,
            transform=ax.get_yaxis_transform(),
            va="center",
            fontweight="bold" if i == 0 else "normal",
        )
    save(fig, root, "thresholds")


def personal(root):
    # Use rounded interval centers and conservative endpoints.
    rows = table(root, "profile")
    bounds = [tuple(map(Decimal, row["u_1_pct"].strip("[]").split(","))) for row in rows]
    centers = [float(((a + b) / 2).quantize(Decimal(".001"))) for a, b in bounds]
    g1, g2 = -float(bounds[1][1]), float(bounds[2][0])
    p = np.sort(np.r_[np.linspace(0, 1, 501), g2 / (g1 + g2)])
    y = np.minimum(p * g1, (1 - p) * g2)
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.9), layout="constrained")
    ax[0].set_title("A   Effect vs. uniform dosing", loc="left")
    ax[0].bar(range(3), centers, width=0.54, color=[TEAL, RUST, TEAL])
    for i, c in enumerate(centers):
        ax[0].text(
            i, c + np.sign(c) * 0.013, f"{c:+.3f}", ha="center", va="bottom" if c > 0 else "top"
        )
    ax[0].axhline(0, color="#849194", lw=1.6)
    ax[0].set(
        xticks=[0, 1, 2],
        ylim=(-0.19, 0.7),
        xlabel=r"Responsiveness diffusivity  $D$",
        ylabel="Change in mean effect (%)",
    )
    ax[1].set_title("B   Gain over common choice", loc="left")
    ax[1].fill_between(p, y, color="#d4ebe7")
    ax[1].plot(p, y, lw=2.4, color=TEAL)
    ax[1].scatter([0.5], [min(g1, g2) / 2], s=26, color=NAVY, zorder=3)
    ax[1].set(
        xlim=(0, 1),
        ylim=(0, 0.068),
        xticks=np.arange(0, 1.01, 0.25),
        xlabel=r"Fraction with $D=1$",
        ylabel="Percentage points",
    )
    save(fig, root, "profiles")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    histories(folder)
    regimen(folder)
    if sys.argv[2] == "full":
        thresholds(folder)
        personal(folder)
