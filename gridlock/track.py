"""Grid locked position tracking.

Phase correlation between frames gives the stage motion, and it drifts like any
dead reckoning. The ruled lines give the position modulo one pitch with no drift
at all. Snapping the dead reckoned position onto the nearest position the lines
allow keeps the best of both: the square count comes from motion, the position
inside the square comes from the ruling. As long as a line is seen before the
motion error reaches half a pitch, no error ever builds up.

Positions are the chamber coordinates of the frame centre, in analysis px along
the lattice axes. A ruled line sits at every multiple of the pitch.
"""

import math
from collections import OrderedDict, deque
from dataclasses import dataclass

import cv2
import numpy as np

from gridlock import grid

MOTION_SCALE = 0.5        # motion runs at half the analysis size
KEY_SIZE = (128, 96)      # keyframes for relocalization
MIN_RESPONSE = 0.05       # phase correlation peak for a motion estimate to be trusted
LOST_AFTER = 3            # frames of bad motion before the position is given up
SNAP_MAX = 0.3            # of a pitch, larger corrections are conflicts, not snaps
MIN_RELOC = 0.12          # keyframe match needed to recover from lost
MAX_KEYFRAMES = 1500      # about 36 MB at KEY_SIZE in float16
SHARP = 0.5               # of the recent best focus


@dataclass
class State:
    u: float
    v: float
    status: str           # tracking, lost or relocated
    locked: tuple         # ruled line snapped on (u, v) this frame
    focus: float          # 0 to 1, against the sharpest recent frame
    response: float       # motion confidence
    conflict: bool = False

    @property
    def sharp(self):
        return self.focus >= SHARP


def _prep(img, size):
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    # high pass removes vignetting and uneven light, which never move with the stage
    return small - cv2.GaussianBlur(small, (0, 0), 6.0)


def _spectrum(hp, window):
    return cv2.dft(hp * window, flags=cv2.DFT_COMPLEX_OUTPUT)


def _correlate(spec_a, spec_b):
    """Phase correlation surface, zero shift at the centre. Peak at the content shift a -> b."""
    cross = cv2.mulSpectrums(spec_b, spec_a, 0, conjB=True)
    mag = np.sqrt(cross[..., 0] ** 2 + cross[..., 1] ** 2) + 1e-9
    cross /= mag[..., None]
    surf = cv2.idft(cross, flags=cv2.DFT_REAL_OUTPUT | cv2.DFT_SCALE)
    return np.fft.fftshift(surf)


def _peak(surf, centre, radius):
    """Subpixel peak of the surface within radius of centre (x, y), as (dx, dy, height)."""
    h, w = surf.shape
    cx, cy = w // 2, h // 2
    x0, x1 = int(max(1, centre[0] + cx - radius)), int(min(w - 2, centre[0] + cx + radius))
    y0, y1 = int(max(1, centre[1] + cy - radius)), int(min(h - 2, centre[1] + cy + radius))
    if x1 <= x0 or y1 <= y0:
        return 0.0, 0.0, 0.0
    win = surf[y0:y1 + 1, x0:x1 + 1]
    iy, ix = np.unravel_index(int(np.argmax(win)), win.shape)
    y, x = iy + y0, ix + x0
    top = float(surf[y, x])

    def para(a, b, c):
        d = a - 2 * b + c
        return 0.0 if d >= 0 else 0.5 * (a - c) / d

    fx = para(surf[y, x - 1], top, surf[y, x + 1])
    fy = para(surf[y - 1, x], top, surf[y + 1, x])
    return x + fx - cx, y + fy - cy, top


class Tracker:
    def __init__(self, lattice, w, h, start=(0.0, 0.0), snap=True):
        self.lattice = lattice
        self.snap = snap  # off only to measure plain dead reckoning
        self.w, self.h = w, h
        self.projector = grid.Projector(w, h, lattice.angle)
        self.size = (int(w * MOTION_SCALE), int(h * MOTION_SCALE))
        self.window = cv2.createHanningWindow(self.size, cv2.CV_32F)
        self.key_window = cv2.createHanningWindow(KEY_SIZE, cv2.CV_32F)
        self.u, self.v = float(start[0]), float(start[1])
        self.status = "tracking"
        self.velocity = (0.0, 0.0)        # content shift per frame, motion px
        self.bad = 0
        self.lost_for = 0
        self.prev = None
        self.static = None                # dust and other marks that ride with the camera
        self.focus_hist = deque(maxlen=150)
        self.keyframes = OrderedDict()
        self.frames = 0
        # a fresh tracker starts anywhere, so the first line on each axis is taken
        # whatever correction it asks for
        self.acquired = [False, False]

    @property
    def pitch(self):
        return self.lattice.pitch

    def update(self, img):
        """Advance by one grayscale analysis frame and return the new State."""
        self.frames += 1
        hp = _prep(img, self.size)
        raw_focus = self._raw_focus(hp)
        cur = hp - self.static if self.static is not None else hp
        spec = _spectrum(cur, self.window)
        response = 0.0
        if self.prev is not None and self.status != "lost":
            response = self._dead_reckon(spec, hp)
        self.prev = spec
        # only frames the motion trusts set the focus reference, so a burst of
        # garbage frames (a bumped cable, a hand over the light) cannot raise it
        if self.status != "lost" and (response >= MIN_RESPONSE or self.frames == 1):
            self.focus_hist.append(raw_focus)
        focus = min(1.0, raw_focus / max(max(self.focus_hist, default=raw_focus), 1e-9))
        if self.status == "lost":
            self.lost_for += 1
            self._relocalize(img, focus)
            if self.status == "lost":
                return State(self.u, self.v, "lost", (False, False), focus, response)
        locked, conflict = self._snap(img)
        if self.status == "tracking" and focus >= SHARP:
            self._keep(img, focus)
        status, self.status = self.status, "tracking"
        return State(self.u, self.v, status, locked, focus, response, conflict)

    # ---- motion ----

    def _dead_reckon(self, spec, hp):
        radius = min(0.45 * self.pitch * MOTION_SCALE, 0.33 * min(self.size))
        surf = _correlate(self.prev, spec)
        dx, dy, top = _peak(surf, self.velocity, radius)
        if top < MIN_RESPONSE:
            self.bad += 1
            if self.bad >= LOST_AFTER:
                self.status = "lost"
                self.lost_for = 0
            return top
        self.bad = 0
        self.velocity = (dx, dy)
        du, dv = self.lattice.to_lattice(dx / MOTION_SCALE, dy / MOTION_SCALE)
        # content moving right means the view moved left over the chamber
        self.u -= du
        self.v -= dv
        if math.hypot(dx, dy) > 2.0:
            # only while moving, so the average keeps what rides with the camera
            if self.static is None:
                self.static = np.zeros_like(hp)
            cv2.addWeighted(self.static, 0.97, hp, 0.03, 0, dst=self.static)
        return top

    def _snap(self, img):
        locked, conflict = [False, False], False
        if not self.snap:
            return tuple(locked), conflict
        fixes = grid.measure(self.projector, img, self.pitch)
        for k, fix in enumerate(fixes):
            if not fix.ok:
                continue
            pos = self.u if k == 0 else self.v
            # a line at local phase means pos + phase is a multiple of the pitch
            corr = grid.wrap(-fix.phase - pos, self.pitch)
            if abs(corr) <= SNAP_MAX * self.pitch or not self.acquired[k]:
                self.acquired[k] = True
                if k == 0:
                    self.u += corr
                else:
                    self.v += corr
                locked[k] = True
            else:
                conflict = True
        return tuple(locked), conflict

    @staticmethod
    def _raw_focus(hp):
        lap = cv2.Laplacian(hp, cv2.CV_32F)
        return float(lap.var()) / (float(hp.var()) + 1e-6)

    # ---- keyframes and recovery ----

    def _key_prep(self, img):
        return _prep(img, KEY_SIZE)

    def _cell(self, u, v):
        return (round(u / (self.w / 2)), round(v / (self.h / 2)))

    def _keep(self, img, focus):
        cell = self._cell(self.u, self.v)
        old = self.keyframes.get(cell)
        if old is not None and old[3] >= focus and math.hypot(old[0] - self.u, old[1] - self.v) < self.w / 4:
            self.keyframes.move_to_end(cell)
            return
        self.keyframes[cell] = (self.u, self.v, self._key_prep(img).astype(np.float16), focus)
        self.keyframes.move_to_end(cell)
        while len(self.keyframes) > MAX_KEYFRAMES:
            self.keyframes.popitem(last=False)

    def _relocalize(self, img, focus):
        if focus < SHARP or not self.keyframes:
            return
        reach = (2 + self.lost_for // 15) * max(self.w, self.h) / 2
        near = sorted((math.hypot(k[0] - self.u, k[1] - self.v), cell, k)
                      for cell, k in self.keyframes.items())
        near = [(d, cell, k) for d, cell, k in near if d <= reach][:24]
        if not near:
            return
        cur = _spectrum(self._key_prep(img), self.key_window)
        scale = KEY_SIZE[0] / self.w
        hits = []
        for _, cell, (ku, kv, kimg, _) in near:
            surf = _correlate(_spectrum(kimg.astype(np.float32), self.key_window), cur)
            dx, dy, top = _peak(surf, (0, 0), min(KEY_SIZE) * 0.45)
            du, dv = self.lattice.to_lattice(dx / scale, dy / scale)
            hits.append((top, ku - du, kv - dv))
        hits.sort(reverse=True)
        top, u, v = hits[0]
        if top < MIN_RELOC:
            return
        # a different place that matches nearly as well means the match is not safe
        for t2, u2, v2 in hits[1:]:
            if math.hypot(u2 - u, v2 - v) > self.pitch / 2 and t2 > 0.8 * top:
                return
        self.u, self.v = u, v
        self.status = "relocated"
        self.bad = 0
        self.velocity = (0.0, 0.0)
