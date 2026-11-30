"""Drawing for the live window: outlined text and the chamber map beside the view."""

import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
GREEN = (90, 220, 90)
GRAY = (150, 150, 150)
DARK = (34, 34, 34)
# bgr, one per kind of organism, picked to stay apart on a brown stained background
KIND_COLOURS = [(60, 60, 255), (255, 170, 40), (60, 230, 60), (230, 70, 230), (40, 230, 230),
                (255, 255, 255), (0, 140, 255), (200, 120, 120), (120, 200, 255)]


def text(img, s, org, scale=0.55, colour=WHITE, thick=1):
    x, y = int(org[0]), int(org[1])
    # the outline is the same text shifted around, as a thicker stroke also makes it wider
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1), (0, 2)):
        cv2.putText(img, s, (x + dx, y + dy), FONT, scale, (0, 0, 0), thick, cv2.LINE_AA)
    cv2.putText(img, s, (x, y), FONT, scale, colour, thick, cv2.LINE_AA)


def plain(img, s, org, scale=0.55, colour=WHITE):
    cv2.putText(img, s, (int(org[0]), int(org[1])), FONT, scale, colour, 1, cv2.LINE_AA)


def band(img, lines, scale=0.55, colour=WHITE):
    """Lines of text on a darkened strip across the top, so they read on a white field."""
    step = int(26 * scale / 0.55)
    h = min(img.shape[0], step * len(lines) + 12)
    cv2.convertScaleAbs(img[:h], dst=img[:h], alpha=0.35)
    for i, line in enumerate(lines):
        text(img, line, (10, step * (i + 1)), scale, colour)


def quad(img, pts, colour, thick=1):
    p = np.round(np.asarray(pts, np.float32)).astype(np.int32)
    cv2.polylines(img, [p], True, colour, thick, cv2.LINE_AA)


class MapPanel:
    """The whole ruled area at a glance: coverage, finished squares, plan targets, marks and the view."""

    MARGIN = 8

    def __init__(self, chamber, w, h):
        self.chamber = chamber
        self.size = (w, h)
        m = self.MARGIN
        self.k = min((w - 2 * m) / chamber.width_um, (h - 2 * m) / chamber.height_um)
        self.mw = max(1, int(round(chamber.width_um * self.k)))
        self.mh = max(1, int(round(chamber.height_um * self.k)))
        self.ox = (w - self.mw) // 2
        self.oy = m
        self.lines = self._line_mask()

    def to_px(self, x_um, y_um):
        return self.ox + x_um * self.k, self.oy + y_um * self.k

    def _line_mask(self):
        ch = self.chamber
        mask = np.zeros((self.mh + 1, self.mw + 1), np.uint8)
        step = ch.pitch_um * self.k
        for axis, n in ((0, ch.cols), (1, ch.rows)):
            for i in range(n + 1):
                major = ch.major_every and i % ch.major_every == 0
                # minor lines only where they would not merge into a solid block
                if not (major or step >= 4 or i in (0, n)):
                    continue
                p = int(round(i * step))
                level = 255 if major or i in (0, n) else 110
                if axis == 0:
                    mask[:, p] = np.maximum(mask[:, p], level)
                else:
                    mask[p, :] = np.maximum(mask[p, :], level)
        return mask

    def draw(self, fractions, done, targets=(), next_target=None, footprint=None, marks=None,
             field_um=None):
        """fractions is (rows, cols) seen per square, done a set of (col, row)."""
        w, h = self.size
        out = np.full((h, w, 3), DARK, np.uint8)
        ch = self.chamber
        cells = np.empty((ch.rows, ch.cols, 3), np.float32)
        f = fractions[..., None]
        cells[:] = (48, 48, 48)
        cells += f * np.array((120, 70, 20), np.float32)
        for col, row in done:
            cells[row, col] = (40, 120, 40)
        tile = cv2.resize(cells.astype(np.uint8), (self.mw, self.mh), interpolation=cv2.INTER_NEAREST)
        roi = out[self.oy:self.oy + self.mh + 1, self.ox:self.ox + self.mw + 1]
        roi[:self.mh, :self.mw] = tile
        lines = self.lines[:roi.shape[0], :roi.shape[1]]
        roi[lines > 0] = np.repeat(lines[lines > 0, None], 3, axis=1) // 2 + 60
        for t in targets:
            self._target(out, t, YELLOW if t is next_target else GRAY, field_um)
        if marks is not None and len(marks):
            px = np.round(marks[:, 0] * self.k + self.ox).astype(int)
            py = np.round(marks[:, 1] * self.k + self.oy).astype(int)
            ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
            for kind in np.unique(marks[ok, 2]).astype(int):
                sel = ok & (marks[:, 2] == kind)
                out[py[sel], px[sel]] = KIND_COLOURS[kind % len(KIND_COLOURS)]
        if footprint is not None:
            quad(out, [self.to_px(x, y) for x, y in footprint], WHITE, 1)
        return out

    def _target(self, img, t, colour, field_um):
        if t.kind == "square":
            p = self.chamber.pitch_um
            x0, y0 = self.to_px(t.col * p, t.row * p)
            x1, y1 = self.to_px((t.col + 1) * p, (t.row + 1) * p)
        else:
            fw, fh = field_um
            x0, y0 = self.to_px(t.x_um - fw / 2, t.y_um - fh / 2)
            x1, y1 = self.to_px(t.x_um + fw / 2, t.y_um + fh / 2)
        cv2.rectangle(img, (int(x0), int(y0)), (int(round(x1)), int(round(y1))), colour, 1)
