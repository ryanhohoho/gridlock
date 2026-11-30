"""Benchmark figures for the read me. Needs matplotlib on top of the requirements.

    python docs/figures.py
"""

import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from gridlock import bench, chamber  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "images")
INK, ACCENT, MUTED = "#16150f", "#005a7d", "#9e9789"
FPS = 15.0

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})


def label(ax, letter):
    ax.text(-0.13, 1.04, letter, transform=ax.transAxes, fontweight="bold", fontsize=9, color=INK)


def main():
    fr = chamber.CHAMBERS["fuchs-rosenthal"]
    sr = chamber.CHAMBERS["sedgewick-rafter"]
    frames = 3000
    lock = bench.run(fr, 1.05, frames, seed=4)
    drift = bench.run(fr, 1.05, frames, seed=4, snap=False)
    sr_lock = bench.run(sr, 2.6, frames, seed=4)

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for r, colour, name in ((drift, MUTED, "motion only"), (lock, ACCENT, "grid lock")):
        err = np.hypot(*(r.estimate - r.truth).T)
        a.plot(np.arange(frames) / FPS, err, color=colour, lw=0.8, label=name)
    a.set_yscale("log")
    a.set_ylim(0.05, 1000)
    a.set_xlim(0, frames / FPS)
    a.axhline(fr.pitch_um / 2, color=INK, lw=0.5, ls=(0, (3, 3)))
    a.text(frames / FPS, fr.pitch_um / 2 * 1.25, "half a square", ha="right", va="bottom", color=INK)
    a.set_xlabel("time (s)")
    a.set_ylabel("position error (µm)")
    a.legend(loc="center", bbox_to_anchor=(0.5, 0.6), ncol=2)
    label(a, "a")

    for r, colour, name in ((lock, ACCENT, "Fuchs-Rosenthal, 1.05 µm/px"),
                            (sr_lock, INK, "Sedgewick-Rafter, 2.6 µm/px")):
        e = np.sort(r.errors)
        b.plot(e, np.arange(1, len(e) + 1) / len(e), color=colour, lw=1.0, label=name)
    b.set_xscale("log")
    b.set_xlim(0.05, 50)
    b.set_ylim(0, 1.0)
    b.set_xlabel("position error (µm)")
    b.set_ylabel("fraction of frames")
    b.legend(loc="lower right", fontsize=7)
    label(b, "b")

    fig.tight_layout(w_pad=2.5)
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, "bench.png"), dpi=220)
    for name, r in (("fuchs-rosenthal lock", lock), ("fuchs-rosenthal motion only", drift),
                    ("sedgewick-rafter lock", sr_lock)):
        s = r.summary()
        print(f"{name}: median {s['median_um']:.2f} um, p95 {s['p95_um']:.2f} um, max {s['max_um']:.1f} um, "
              f"wrong square {s['wrong_square'] * 100:.2f}%, lost {s['lost']}, {s['ms_per_frame']:.1f} ms/frame")


if __name__ == "__main__":
    main()
