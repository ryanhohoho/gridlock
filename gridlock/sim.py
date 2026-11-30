"""Synthetic counting chamber views with known positions, for tests and benchmarks.

Chamber coordinates are in um with the origin at the top-left corner of the ruled
grid, x along the columns and y down the rows. A camera view is described by the
chamber position of its centre pixel, so every rendered frame has an exact answer.
"""

import hashlib
import math

import cv2
import numpy as np

BUCKET_UM = 100.0


class Slide:
    def __init__(self, chamber, um_per_px, angle_deg=0.6, seed=0, organisms_per_mm2=30.0,
                 debris_per_mm2=1500.0, line_um=2.0, triple_gap_um=8.0, vignette=0.3, noise=3.0, dust=0):
        self.chamber = chamber
        self.um_per_px = float(um_per_px)
        self.angle = math.radians(angle_deg)
        self.seed = seed
        self.organisms_per_mm2 = organisms_per_mm2
        self.debris_per_mm2 = debris_per_mm2
        self.line_um = line_um
        self.triple_gap_um = triple_gap_um
        self.vignette = vignette
        self.noise = noise
        self.dust = dust  # dark specks on the sensor, which stay put while the slide moves
        self._cache = {}
        self._grids = {}

    # ---- geometry ----

    def _pixel_grid(self, w, h):
        key = (w, h)
        if key not in self._grids:
            j, i = np.meshgrid(np.arange(w, dtype=np.float32) - (w - 1) / 2,
                               np.arange(h, dtype=np.float32) - (h - 1) / 2)
            c, s = math.cos(self.angle), math.sin(self.angle)
            # camera axes rotated into chamber axes, in um from the view centre
            dx = (c * j - s * i) * self.um_per_px
            dy = (s * j + c * i) * self.um_per_px
            r2 = (j * j + i * i) / ((w / 2) ** 2 + (h / 2) ** 2)
            vig = (1.0 - self.vignette * r2).astype(np.float32)
            if self.dust:
                rng = np.random.default_rng(self.seed + 991)
                specks = np.zeros((h, w), np.float32)
                for _ in range(self.dust):
                    cv2.circle(specks, (int(rng.uniform(0, w)), int(rng.uniform(0, h))),
                               int(rng.uniform(3, 12)), float(rng.uniform(0.15, 0.4)), -1, cv2.LINE_AA)
                vig *= 1.0 - cv2.GaussianBlur(specks, (0, 0), 2.5)
            self._grids[key] = (dx, dy, vig)
        return self._grids[key]

    def to_pixel(self, x_um, y_um, cx_um, cy_um, w, h):
        c, s = math.cos(self.angle), math.sin(self.angle)
        dx, dy = (x_um - cx_um) / self.um_per_px, (y_um - cy_um) / self.um_per_px
        return (c * dx + s * dy + (w - 1) / 2, -s * dx + c * dy + (h - 1) / 2)

    # ---- the ruling ----

    def _line_profile(self, d):
        # etched lines in brightfield: a bright core with dark shoulders. looked up
        # from a table, as two exps over every pixel were most of the render time
        if not hasattr(self, "_lut"):
            s = self.line_um
            self._lut_r = 8.0 * 2.2 * s
            self._lut_step = 0.02
            t = np.arange(-self._lut_r, self._lut_r + self._lut_step, self._lut_step)
            lut = 0.22 * np.exp(-t * t / (2 * s * s)) - 0.30 * np.exp(-t * t / (2 * (2.2 * s) ** 2))
            lut[0] = lut[-1] = 0.0
            self._lut = lut.astype(np.float32)
        idx = np.clip(np.rint((d + self._lut_r) / self._lut_step), 0, len(self._lut) - 1).astype(np.int32)
        return self._lut[idx]

    def _ruling(self, x, y):
        ch = self.chamber
        p = ch.pitch_um
        out = np.zeros_like(x)
        for a, b, n_lines, span in ((x, y, ch.cols, ch.height_um), (y, x, ch.rows, ch.width_um)):
            k = np.rint(a / p)
            d = a - k * p
            on = (k >= 0) & (k <= n_lines) & (b >= -p * 0.05) & (b <= span + p * 0.05)
            prof = self._line_profile(d)
            if ch.major_every:
                major = (k % ch.major_every) == 0
                g = self.triple_gap_um
                prof = prof + major * (self._line_profile(d - g) + self._line_profile(d + g))
            out += np.where(on, prof, 0.0)
        return out

    # ---- organisms and debris, from a spatial hash so every view agrees ----

    def _bucket(self, bx, by):
        key = (bx, by)
        if key in self._cache:
            return self._cache[key]
        h = hashlib.blake2b(f"{self.seed}:{bx}:{by}".encode(), digest_size=8).digest()
        rng = np.random.default_rng(int.from_bytes(h, "little"))
        area_mm2 = (BUCKET_UM / 1000.0) ** 2
        n_org = rng.poisson(self.organisms_per_mm2 * area_mm2)
        n_deb = rng.poisson(self.debris_per_mm2 * area_mm2)
        org = np.column_stack([
            bx * BUCKET_UM + rng.uniform(0, BUCKET_UM, n_org),
            by * BUCKET_UM + rng.uniform(0, BUCKET_UM, n_org),
            np.clip(rng.lognormal(math.log(7.0), 0.5, n_org), 2.5, 40.0),   # radius um
            rng.uniform(0.45, 1.0, n_org),                                  # axis ratio
            rng.uniform(0, 180, n_org),                                     # angle deg
            rng.uniform(0.25, 0.6, n_org),                                  # darkness
        ])
        deb = np.column_stack([
            bx * BUCKET_UM + rng.uniform(0, BUCKET_UM, n_deb),
            by * BUCKET_UM + rng.uniform(0, BUCKET_UM, n_deb),
            rng.uniform(0.6, 1.8, n_deb),
            rng.uniform(-0.25, 0.35, n_deb),
        ])
        if len(self._cache) > 4096:
            self._cache.clear()
        self._cache[key] = (org, deb)
        return org, deb

    def organisms(self, x0, y0, x1, y1):
        """Every organism with its centre inside the box, as rows of x, y, radius, ..."""
        rows = []
        for bx in range(int(math.floor(x0 / BUCKET_UM)), int(math.floor(x1 / BUCKET_UM)) + 1):
            for by in range(int(math.floor(y0 / BUCKET_UM)), int(math.floor(y1 / BUCKET_UM)) + 1):
                org, _ = self._bucket(bx, by)
                rows.append(org)
        org = np.concatenate(rows) if rows else np.zeros((0, 6))
        keep = (org[:, 0] >= x0) & (org[:, 0] < x1) & (org[:, 1] >= y0) & (org[:, 1] < y1)
        return org[keep]

    def _draw_particles(self, img, cx, cy, w, h):
        # an organism up to 40 um across can reach in from outside the view
        half = 0.5 * math.hypot(w, h) * self.um_per_px + 45.0
        orgs, debs = [], []
        for bx in range(int(math.floor((cx - half) / BUCKET_UM)), int(math.floor((cx + half) / BUCKET_UM)) + 1):
            for by in range(int(math.floor((cy - half) / BUCKET_UM)), int(math.floor((cy + half) / BUCKET_UM)) + 1):
                org, deb = self._bucket(bx, by)
                orgs.append(org)
                debs.append(deb)
        self._splat_debris(img, np.concatenate(debs), cx, cy, w, h)
        ppu = 1.0 / self.um_per_px
        for x, y, r, ratio, ang, dark in np.concatenate(orgs):
            px, py = self.to_pixel(x, y, cx, cy, w, h)
            rp = r * ppu
            if -rp < px < w + rp and -rp < py < h + rp:
                # 4 fractional bits, so subpixel positions survive cv2's integer drawing
                axes = (max(1, int(rp * 16)), max(1, int(rp * ratio * 16)))
                a = ang - math.degrees(self.angle)
                centre = (int(px * 16), int(py * 16))
                cv2.ellipse(img, centre, axes, a, 0, 360, float(-dark), -1, cv2.LINE_AA, 4)
                cv2.ellipse(img, centre, axes, a, 0, 360, 0.12, max(1, int(rp * 0.15)), cv2.LINE_AA, 4)

    def _splat_debris(self, img, deb, cx, cy, w, h):
        # debris is a pixel or two across, so it is splatted bilinearly and blurred
        # once instead of drawn one circle at a time
        if not len(deb):
            return
        px, py = self.to_pixel(deb[:, 0], deb[:, 1], cx, cy, w, h)
        keep = (px >= 0) & (px < w - 1) & (py >= 0) & (py < h - 1)
        px, py, v = px[keep], py[keep], deb[keep, 3]
        x0, y0 = np.floor(px).astype(int), np.floor(py).astype(int)
        fx, fy = px - x0, py - y0
        dots = np.zeros_like(img)
        for ox, oy, wt in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                           (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.add.at(dots, (y0 + oy, x0 + ox), -v * wt * 3.0)
        img += cv2.GaussianBlur(dots, (0, 0), max(0.7, 1.0 / self.um_per_px))

    # ---- one camera frame ----

    def render(self, cx_um, cy_um, w=640, h=512, defocus_px=0.0, motion_px=(0.0, 0.0), rng=None):
        """8 bit grayscale view centred on (cx_um, cy_um)."""
        dx, dy, vig = self._pixel_grid(w, h)
        x, y = dx + np.float32(cx_um), dy + np.float32(cy_um)
        img = 0.62 + self._ruling(x, y).astype(np.float32)
        # particles are drawn on their own layer and added, since cv2 drawing sets
        # pixels rather than blending them
        layer = np.zeros_like(img)
        self._draw_particles(layer, cx_um, cy_um, w, h)
        img += layer
        if defocus_px > 0.3:
            img = cv2.GaussianBlur(img, (0, 0), defocus_px)
        mx, my = motion_px
        n = int(round(math.hypot(mx, my)))
        if n >= 2:
            k = np.zeros((n | 1, n | 1), np.float32)
            c = n // 2
            cv2.line(k, (int(c - mx / 2), int(c - my / 2)), (int(c + mx / 2), int(c + my / 2)), 1.0, 1)
            img = cv2.filter2D(img, -1, k / k.sum())
        img = img * vig * 255.0
        if self.noise:
            rng = rng if rng is not None else np.random.default_rng()
            img += rng.normal(0.0, self.noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 255).astype(np.uint8)


def tint(gray):
    """Lugol's brown, so a simulated feed looks like the real one in the app."""
    g = gray.astype(np.float32)
    bgr = np.stack([g * 0.78, g * 0.86, g], axis=-1)
    return np.clip(bgr, 0, 255).astype(np.uint8)


def sweep(chamber, n, fps=15.0, seed=0, speed_um_s=180.0, start=None, slews=True):
    """A hand driven path over the ruled area: wandering, pausing and the odd fast slew.

    Returns an (n, 4) array of x, y, vx, vy in um and um per frame.
    """
    rng = np.random.default_rng(seed)
    margin = chamber.pitch_um * 0.3
    lo = np.array([margin, margin])
    hi = np.array([chamber.width_um - margin, chamber.height_um - margin])
    pos = np.array(start if start is not None else rng.uniform(lo, hi), dtype=float)
    vel = np.zeros(2)
    dt = 1.0 / fps
    out = np.zeros((n, 4))
    mode, left = "move", rng.integers(20, 60)
    for t in range(n):
        if left <= 0:
            r = rng.random()
            if slews and r < 0.08:
                mode, left = "slew", rng.integers(3, 8)
                ang = rng.uniform(0, 2 * math.pi)
                vel = 6.0 * speed_um_s * np.array([math.cos(ang), math.sin(ang)])
            elif r < 0.3:
                mode, left = "hold", rng.integers(int(fps), int(3 * fps))
            else:
                mode, left = "move", rng.integers(int(fps), int(5 * fps))
        left -= 1
        if mode == "hold":
            vel *= 0.6
        elif mode == "move":
            # ornstein-uhlenbeck velocity, a hand on the stage knobs is smooth but not straight
            vel += -0.15 * vel + rng.normal(0, 0.35 * speed_um_s, 2)
        for k in range(2):
            if (pos[k] < lo[k] and vel[k] < 0) or (pos[k] > hi[k] and vel[k] > 0):
                vel[k] = -vel[k]
        step = vel * dt
        out[t] = (*pos, *step)
        pos = pos + step
    return out
