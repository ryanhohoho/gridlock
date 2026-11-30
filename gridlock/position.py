"""Tracker pixels to chamber micrometres.

The tracker knows where the view is modulo nothing but an unknown whole number of
squares, as it starts wherever the slide happens to be. The user tells it which
square the view starts on, and can nudge that by one square at a time if the
readout and the eyepiece disagree.
"""

import math


class Position:
    def __init__(self, chamber, lattice):
        self.chamber = chamber
        self.lattice = lattice
        self.offset = (0, 0)   # whole squares added to the tracker's own count

    @property
    def pitch(self):
        return self.lattice.pitch

    @property
    def um_per_px(self):
        return self.chamber.pitch_um / self.lattice.pitch

    def anchor(self, u, v, col, row):
        """Make the square under tracker position (u, v) be (col, row)."""
        self.offset = (col - math.floor(u / self.pitch), row - math.floor(v / self.pitch))

    def nudge(self, dcol, drow):
        self.offset = (self.offset[0] + dcol, self.offset[1] + drow)

    def um(self, u, v):
        p, (oc, orow) = self.chamber.pitch_um, self.offset
        return (u / self.pitch + oc) * p, (v / self.pitch + orow) * p

    def square(self, u, v):
        x, y = self.um(u, v)
        return math.floor(x / self.chamber.pitch_um), math.floor(y / self.chamber.pitch_um)

    def image_to_um(self, px, py, u, v, w, h):
        """Chamber um of an analysis frame pixel, for the frame centred on (u, v)."""
        du, dv = self.lattice.to_lattice(px - (w - 1) / 2, py - (h - 1) / 2)
        return self.um(u + du, v + dv)

    def um_to_image(self, x, y, u, v, w, h):
        cx, cy = self.um(u, v)
        k = 1.0 / self.um_per_px
        dx, dy = self.lattice.to_image((x - cx) * k, (y - cy) * k)
        return dx + (w - 1) / 2, dy + (h - 1) / 2

    def view_corners(self, u, v, w, h):
        return [self.image_to_um(px, py, u, v, w, h) for px, py in ((0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1))]
