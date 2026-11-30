"""Tracking error against the simulator's ground truth, with and without the grid lock."""

import math
import time
from dataclasses import dataclass

import numpy as np

from . import grid, sim, track


@dataclass
class Result:
    errors: np.ndarray        # um per tracked frame
    truth: np.ndarray         # (n, 2) true view centres in um
    estimate: np.ndarray      # (n, 2), nan while lost
    wrong_square: int         # frames clear of the lines that report the wrong square
    checked: int
    lost: int
    ms_per_frame: float

    def summary(self):
        e = self.errors
        return {
            "median_um": float(np.median(e)),
            "p95_um": float(np.percentile(e, 95)),
            "max_um": float(e.max()),
            "wrong_square": self.wrong_square / max(1, self.checked),
            "lost": self.lost,
            "ms_per_frame": self.ms_per_frame,
        }


def run(chamber, um_per_px=1.05, frames=1500, seed=4, snap=True, slews=True, angle_deg=1.3, size=(640, 512)):
    slide = sim.Slide(chamber, um_per_px, angle_deg=angle_deg, seed=seed + 7)
    path = sim.sweep(chamber, frames, seed=seed, slews=slews, speed_um_s=190 * um_per_px)
    rng = np.random.default_rng(seed)
    # same lattice either way, so the two runs differ only in the snapping
    lattice = grid.Lattice(math.radians(angle_deg), chamber.pitch_um / um_per_px)
    k = um_per_px
    tr = track.Tracker(lattice, *size, start=(path[0, 0] / k, path[0, 1] / k), snap=snap)
    tr.acquired = [True, True]
    est = np.full((frames, 2), np.nan)
    errs, lost, wrong, checked, spent = [], 0, 0, 0, 0.0
    p = chamber.pitch_um
    for i, (x, y, vx, vy) in enumerate(path):
        img = slide.render(x, y, *size, motion_px=(-vx / k * 0.5, -vy / k * 0.5), rng=rng)
        t0 = time.perf_counter()
        st = tr.update(img)
        spent += time.perf_counter() - t0
        if st.status == "lost":
            lost += 1
            continue
        ex, ey = st.u * k, st.v * k
        est[i] = ex, ey
        errs.append(math.hypot(ex - x, ey - y))
        # within a few um of a line the square is genuinely ambiguous
        if min(x % p, p - x % p, y % p, p - y % p) >= 5:
            checked += 1
            wrong += (math.floor(ex / p), math.floor(ey / p)) != (math.floor(x / p), math.floor(y / p))
    return Result(np.array(errs), path[:, :2].copy(), est, wrong, checked, lost, spent / frames * 1000)
