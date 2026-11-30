"""Lattice detection: the ruling's angle and pitch, and where its lines sit in a frame.

Everything works on line profiles. A frame is projected onto the two lattice axes
(the mean of each column of pixels along a ruled line), so a ruled line that
spans the frame becomes one sharp spike while organisms and noise average out.
The lattice axes are u = cos(a) * x - sin(a) * y and v = sin(a) * x + cos(a) * y
in image pixels from the frame centre, where a is the lattice angle.
"""

import math
from dataclasses import dataclass

import cv2
import numpy as np

HP_SIGMA = 5.0          # px, profile high pass. wider than a line, narrower than a square
MIN_STRENGTH = 0.45     # |c| / sum(e) for a lattice phase to count as seen
MIN_HALF_STRENGTH = 0.35
MAX_HALF_SPLIT = 0.06   # of a pitch, the two halves of the frame must agree on the lines
MIN_CONTRAST = 12.0     # peak line energy over the median of the profile


@dataclass(frozen=True)
class Lattice:
    angle: float   # radians
    pitch: float   # analysis px between ruled lines

    def to_lattice(self, dx, dy):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return c * dx - s * dy, s * dx + c * dy

    def to_image(self, du, dv):
        c, s = math.cos(self.angle), math.sin(self.angle)
        return c * du + s * dv, -s * du + c * dv


@dataclass(frozen=True)
class LineFix:
    phase: float      # local coordinate of a ruled line, wrapped to [-pitch/2, pitch/2)
    strength: float
    ok: bool


class Projector:
    """Line profiles along both lattice axes, precomputed for one frame size and angle.

    Each axis is split into the two halves of the frame along the other axis, so a
    caller can check that a line runs right across the frame (a ruled line) rather
    than being one organism.
    """

    def __init__(self, w, h, angle):
        self.w, self.h, self.angle = w, h, angle
        j, i = np.meshgrid(np.arange(w, dtype=np.float32) - (w - 1) / 2,
                           np.arange(h, dtype=np.float32) - (h - 1) / 2)
        c, s = math.cos(angle), math.sin(angle)
        u = c * j - s * i
        v = s * j + c * i
        self.axes = []
        for a, b in ((u, v), (v, u)):
            off = math.floor(float(a.min()))
            n = int(math.floor(float(a.max()))) - off + 1
            idx = (np.floor(a - off).astype(np.int32) + n * (b >= 0)).ravel()
            counts = np.bincount(idx, minlength=2 * n).reshape(2, n).astype(np.float32)
            # bins in the rotated corners only hold a few pixels and are mostly noise
            valid = counts.min(axis=0) >= 0.3 * counts.max()
            centres = off + np.arange(n, dtype=np.float32) + 0.5
            self.axes.append((idx, n, np.maximum(counts, 1.0), valid, centres))

    def profiles(self, img):
        """Mean intensity per bin, as two (2, n) arrays: one row per half of the frame."""
        flat = img.ravel().astype(np.float32, copy=False)
        out = []
        for idx, n, counts, _, _ in self.axes:
            out.append(np.bincount(idx, weights=flat, minlength=2 * n).reshape(2, n) / counts)
        return out


def line_energy(prof, valid):
    """Squared high pass of a profile, zero where the profile is unreliable.

    Squaring makes it polarity blind, since ruled lines can image dark, bright, or
    as a bright core with dark shoulders depending on focus.
    """
    p = np.where(valid, prof, 0.0).astype(np.float32)
    wt = valid.astype(np.float32)
    # normalised blur, so the baseline is not dragged towards zero at the edges
    k = (0, 0)
    base = cv2.GaussianBlur(p[None, :], k, HP_SIGMA, borderType=cv2.BORDER_CONSTANT)[0]
    norm = cv2.GaussianBlur(wt[None, :], k, HP_SIGMA, borderType=cv2.BORDER_CONSTANT)[0]
    hp = np.where(valid, p - base / np.maximum(norm, 1e-3), 0.0)
    e = cv2.GaussianBlur((hp * hp)[None, :], k, 1.0)[0]
    # the edge bins carry a step from the blur, so they never count as a line
    edge = cv2.erode(valid.astype(np.uint8)[None, :], np.ones((1, int(2 * HP_SIGMA) + 1), np.uint8))[0]
    return np.where(edge > 0, e, 0.0)


def _coeff(e, centres, pitch):
    return np.sum(e * np.exp(-2j * np.pi * centres / pitch))


def wrap(x, pitch):
    return (x + pitch / 2) % pitch - pitch / 2


def line_phase(halves, valid, centres, pitch):
    """Where the ruled lines sit along one axis, from the two half-frame profiles."""
    e0, e1 = (line_energy(h, valid) for h in halves)
    e = e0 + e1
    tot = float(e.sum())
    if tot <= 0:
        return LineFix(0.0, 0.0, False)
    c = _coeff(e, centres, pitch)
    strength = abs(c) / tot
    phase = wrap(-math.atan2(c.imag, c.real) * pitch / (2 * math.pi), pitch)
    ok = strength >= MIN_STRENGTH and float(e.max()) >= MIN_CONTRAST * max(float(np.median(e[e > 0])), 1e-9)
    if ok:
        ph = []
        for eh in (e0, e1):
            th = float(eh.sum())
            ch = _coeff(eh, centres, pitch)
            if th <= 0 or abs(ch) / th < MIN_HALF_STRENGTH:
                ok = False
                break
            ph.append(-math.atan2(ch.imag, ch.real) * pitch / (2 * math.pi))
        if ok and abs(wrap(ph[0] - ph[1], pitch)) > MAX_HALF_SPLIT * pitch:
            ok = False
    return LineFix(phase, strength, ok)


def measure(projector, img, pitch):
    """LineFix for the u and v axes of one frame."""
    fixes = []
    for (halves, (_, _, _, valid, centres)) in zip(projector.profiles(img), projector.axes):
        fixes.append(line_phase(halves, valid, centres, pitch))
    return fixes


# ---- calibration: finding the angle and the pitch with no prior ----

def _sharpness(img, angle):
    pr = Projector(img.shape[1], img.shape[0], angle)
    total = 0.0
    for halves, (_, _, _, valid, _) in zip(pr.profiles(img), pr.axes):
        e = line_energy(halves.mean(axis=0), valid)
        total += float(e.sum()) / max(int(valid.sum()), 1)
    return total


def estimate_angle(img):
    """Lattice angle in radians, in [-45, 45) degrees, from the sharpest projection."""
    full = img.astype(np.float32)
    half = cv2.resize(full, (img.shape[1] // 2, img.shape[0] // 2), interpolation=cv2.INTER_AREA)
    quarter = cv2.resize(half, (img.shape[1] // 4, img.shape[0] // 4), interpolation=cv2.INTER_AREA)
    # a sweep is cheap at quarter size, and each finer step only searches around
    # the last, which keeps the whole search near 0.2 s
    best = max(np.arange(-45.0, 45.0, 1.5), key=lambda a: _sharpness(quarter, math.radians(a)))
    for span, step, src in ((2.0, 0.2, half), (0.2, 0.02, half), (0.03, 0.01, full)):
        best = max(np.arange(best - span, best + span + step / 2, step),
                   key=lambda a: _sharpness(src, math.radians(a)))
    return math.radians(((best + 45.0) % 90.0) - 45.0)


def _period_score(energies, pitch):
    num = sum(abs(_coeff(e, c, pitch)) for e, c in energies)
    den = sum(float(e.sum()) for e, _ in energies)
    return num / den if den > 0 else 0.0


def estimate_pitch(img, angle, min_px=12.0):
    """Ruling pitch in px from a periodogram of the line energy on both axes.

    Needs about two pitches visible on the shorter side of the frame. Returns
    (pitch, score), with score near 1 for a clean lattice and near 0 for none.
    """
    pr = Projector(img.shape[1], img.shape[0], angle)
    energies = []
    spans = []
    for halves, (_, _, _, valid, centres) in zip(pr.profiles(img), pr.axes):
        energies.append((line_energy(halves.mean(axis=0), valid), centres))
        spans.append(float(valid.sum()))
    max_px = min(spans) / 1.8
    if max_px <= min_px:
        return None, 0.0
    cand = np.geomspace(min_px, max_px, 800)
    scores = np.array([_period_score(energies, p) for p in cand])
    best = float(cand[int(scores.argmax())])
    fine = np.linspace(best * 0.985, best * 1.015, 121)
    best = float(fine[int(np.argmax([_period_score(energies, p) for p in fine]))])
    # a lattice also scores at half and a third of its pitch, so climb back up
    # while the multiple still explains the lines about as well
    for _ in range(4):
        s0 = _period_score(energies, best)
        up = [m * best for m in (2, 3) if m * best <= max_px and _period_score(energies, m * best) >= 0.8 * s0]
        if not up:
            break
        best = max(up)
    # half the pitch fits two lines just as well, it only shows as an empty
    # slot halfway between them, so double up until every slot has a line
    while _empty_slots(energies, best) and 2 * best <= max(spans) / 1.05:
        best *= 2
    if _empty_slots(energies, best):
        return None, 0.0
    # the periodogram always returns something, so a pitch only counts when two
    # separate lines on one axis agree with it
    fit = _fit_pitch(energies, best)
    if fit is None:
        return None, 0.0
    return fit, _period_score(energies, fit)


def line_positions(e, centres, min_rel=0.2):
    """Subpixel centres of the separate lines in a line energy profile.

    Peaks closer than a few px are one ruled line (double edges, or the triple
    lines between large squares), so each cluster gives one energy weighted centre.
    """
    if not e.any():
        return []
    thr = min_rel * float(e.max())
    peaks = [i for i in range(1, len(e) - 1) if e[i] >= thr and e[i] >= e[i - 1] and e[i] > e[i + 1]]
    r = int(2 * HP_SIGMA)
    clusters = []
    for i in peaks:
        if clusters and i - clusters[-1][-1] < 2 * r:
            clusters[-1].append(i)
        else:
            clusters.append([i])
    nz = np.flatnonzero(e)
    pos = []
    for cl in clusters:
        lo, hi = max(0, cl[0] - r), min(len(e), cl[-1] + r + 1)
        # a line cut off by the frame edge has its centre pulled inwards
        if lo <= nz[0] or hi > nz[-1]:
            continue
        w = e[lo:hi]
        pos.append(float(np.sum(w * centres[lo:hi]) / np.sum(w)))
    return pos


def _matched_lines(e, centres, pitch):
    """(k, position) of each line that sits on the lattice the periodogram phase gives."""
    c = _coeff(e, centres, pitch)
    phase = -math.atan2(c.imag, c.real) * pitch / (2 * math.pi)
    kept = []
    for y in line_positions(e, centres):
        k = round((y - phase) / pitch)
        if abs(y - phase - k * pitch) <= 0.08 * pitch:
            kept.append((k, y))
    return phase, kept


def _empty_slots(energies, pitch, tol=0.05, min_rel=0.2):
    """True when, on an axis with lines, a line the pitch predicts inside the frame is not there."""
    for e, centres in energies:
        phase, kept = _matched_lines(e, centres, pitch)
        if len({k for k, _ in kept}) < 2:
            continue
        step = centres[1] - centres[0]
        ref = float(np.median([e[min(len(e) - 1, max(0, int(round((y - centres[0]) / step))))] for _, y in kept]))
        k = math.ceil((centres[0] + tol * pitch - phase) / pitch)
        while phase + k * pitch <= centres[-1] - tol * pitch:
            y = phase + k * pitch
            i0 = int(np.searchsorted(centres, y - tol * pitch))
            i1 = int(np.searchsorted(centres, y + tol * pitch)) + 1
            if i1 <= i0 or float(e[i0:i1].max()) < min_rel * ref:
                return True
            k += 1
    return False


def _fit_pitch(energies, guess):
    # least squares over every line on both axes: pos = phase_axis + k * pitch,
    # which is much tighter than the periodogram when only 2 or 3 lines show.
    # each line's k comes from the periodogram's own phase, so a stray peak from
    # an organism is an outlier rather than the reference
    rows, ys = [], []
    for ax, (e, centres) in enumerate(energies):
        _, kept = _matched_lines(e, centres, guess)
        if len({k for k, _ in kept}) < 2:
            continue
        for k, y in kept:
            rows.append([k, 1.0 if ax == 0 else 0.0, 1.0 if ax == 1 else 0.0])
            ys.append(y)
    if not ys:
        return None
    # two lines on one axis already fix the pitch exactly
    sol, *_ = np.linalg.lstsq(np.array(rows), np.array(ys), rcond=None)
    pitch = float(sol[0])
    return pitch if abs(pitch - guess) < 0.05 * guess else None


def calibrate(frames, min_score=0.5):
    """Lattice from a few frames of the same ruling. None if the ruling is not clear."""
    angles, pitches = [], []
    for f in frames:
        a = estimate_angle(f)
        p, score = estimate_pitch(f, a)
        if p is not None and score >= min_score:
            angles.append(a)
            pitches.append(p)
    if not pitches:
        return None
    return Lattice(float(np.median(angles)), float(np.median(pitches)))
