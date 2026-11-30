"""Which parts of the chamber have been seen in focus, and where to look next.

Coverage is a raster over the ruled area with a few cells per square, so the
fraction of a square that has been looked at is one block mean. Sampling plans
are drawn once from a printed seed, so a plan can be repeated or audited.
"""

import math
from dataclasses import dataclass

import numpy as np


class Coverage:
    def __init__(self, chamber, cells=8):
        self.chamber = chamber
        self.cells = cells
        self.raster = np.zeros((chamber.rows * cells, chamber.cols * cells), np.uint8)

    def add_view(self, corners_um):
        """Mark a convex view footprint, given as 4 (x, y) corners in um.

        A cell counts when its centre is inside the footprint, tested with half
        planes. cv2.fillConvexPoly also fills cells the edge only touches, which
        made exactly one square bleed into its neighbours.
        """
        k = self.cells / self.chamber.pitch_um
        pts = np.asarray(corners_um, np.float64) * k
        h, w = self.raster.shape
        x0, y0 = max(0, int(np.floor(pts[:, 0].min()))), max(0, int(np.floor(pts[:, 1].min())))
        x1, y1 = min(w, int(np.ceil(pts[:, 0].max()))), min(h, int(np.ceil(pts[:, 1].max())))
        if x1 <= x0 or y1 <= y0:
            return
        cx, cy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        sides = []
        for (ax, ay), (bx, by) in zip(pts, np.roll(pts, -1, axis=0)):
            sides.append((bx - ax) * (cy - ay) - (by - ay) * (cx - ax))
        sides = np.stack(sides)
        inside = np.all(sides >= 0, axis=0) | np.all(sides <= 0, axis=0)
        self.raster[y0:y1, x0:x1][inside] = 255

    def fractions(self):
        """(rows, cols) array of the seen fraction of each square, 0 to 1."""
        c = self.cells
        r = self.raster.reshape(self.chamber.rows, c, self.chamber.cols, c)
        return r.mean(axis=(1, 3)) / 255.0

    def fraction(self, col, row):
        c = self.cells
        return float(self.raster[row * c:(row + 1) * c, col * c:(col + 1) * c].mean()) / 255.0

    def total(self):
        return float(self.raster.mean()) / 255.0


@dataclass(frozen=True)
class Target:
    kind: str            # square or field
    x_um: float          # centre of the target
    y_um: float
    col: int
    row: int
    label: str


def random_squares(chamber, n, seed):
    if n > chamber.cols * chamber.rows:
        raise ValueError(f"the {chamber.name} only has {chamber.cols * chamber.rows} squares")
    rng = np.random.default_rng(seed)
    picks = rng.choice(chamber.cols * chamber.rows, size=n, replace=False)
    out = []
    for i in picks:
        row, col = divmod(int(i), chamber.cols)
        out.append(Target("square", (col + 0.5) * chamber.pitch_um, (row + 0.5) * chamber.pitch_um,
                          col, row, chamber.label(col, row)))
    return out


def random_fields(chamber, n, field_um, seed, tries=10000):
    """n field centres, uniform over the ruled area, with fields fully inside it and not overlapping."""
    fw, fh = field_um
    if fw >= chamber.width_um or fh >= chamber.height_um:
        raise ValueError("the field is larger than the ruled area")
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(tries):
        if len(out) == n:
            break
        x = rng.uniform(fw / 2, chamber.width_um - fw / 2)
        y = rng.uniform(fh / 2, chamber.height_um - fh / 2)
        if all(abs(x - t.x_um) >= fw or abs(y - t.y_um) >= fh for t in out):
            col, row = int(x // chamber.pitch_um), int(y // chamber.pitch_um)
            out.append(Target("field", x, y, col, row, f"field {len(out) + 1}"))
    if len(out) < n:
        raise ValueError(f"only {len(out)} non-overlapping fields of {fw:.0f} x {fh:.0f} um fit")
    return out


def reached(target, x_um, y_um, chamber, field_tol_um=25.0):
    if target.kind == "square":
        # centre inside the square, clear of its ruled lines
        m = 0.1 * chamber.pitch_um
        return (target.col * chamber.pitch_um + m <= x_um < (target.col + 1) * chamber.pitch_um - m
                and target.row * chamber.pitch_um + m <= y_um < (target.row + 1) * chamber.pitch_um - m)
    return math.hypot(x_um - target.x_um, y_um - target.y_um) <= field_tol_um


def directions(target, x_um, y_um, chamber):
    """Short guidance to a target, in squares for a square and in um for a field."""
    dx, dy = target.x_um - x_um, target.y_um - y_um
    if target.kind == "square":
        cols = target.col - int(math.floor(x_um / chamber.pitch_um))
        rows = target.row - int(math.floor(y_um / chamber.pitch_um))
        parts = []
        if cols:
            parts.append(f"{abs(cols)} {'right' if cols > 0 else 'left'}")
        if rows:
            parts.append(f"{abs(rows)} {'down' if rows > 0 else 'up'}")
        return ", ".join(parts) if parts else "here"
    parts = []
    if abs(dx) >= 1:
        parts.append(f"{abs(dx):.0f} um {'right' if dx > 0 else 'left'}")
    if abs(dy) >= 1:
        parts.append(f"{abs(dy):.0f} um {'down' if dy > 0 else 'up'}")
    return ", ".join(parts) if parts else "here"
