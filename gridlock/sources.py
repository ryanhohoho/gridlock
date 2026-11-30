"""Frame sources: a camera, a recorded video, an old Dino-Lite through DinoCam's driver, or the simulator.

Every source hands back BGR frames from read() and None when there are no more.
"""

import sys

import cv2
import numpy as np

from . import sim


class SourceError(RuntimeError):
    pass


class CameraSource:
    name = "camera"

    def __init__(self, index=0, width=None, height=None):
        backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            raise SourceError(f"No camera at index {index}. Plug in the microscope camera, "
                              f"or pick another one with --camera 1.")
        if width and height:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 30.0

    def read(self):
        # a camera drops the odd frame, only a long run of misses means it is gone
        for _ in range(30):
            ok, frame = self.cap.read()
            if ok:
                return frame
        raise SourceError("The camera stopped sending frames. Check its cable and start again.")

    def close(self):
        self.cap.release()


class VideoSource:
    name = "video"

    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise SourceError(f"Could not open {path} as a video.")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if 1 <= fps <= 240 else 15.0
        self.frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self):
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        self.cap.release()


class DinoLiteSource:
    """The AM413T family through DinoCam's userspace driver (github.com/ryanhohoho/dinocam)."""

    name = "dino-lite"
    fps = 15.0

    def __init__(self):
        try:
            import dinolite
        except ImportError:
            raise SourceError("The old Dino-Lite driver comes from DinoCam. Put dinolite.py from "
                              "github.com/ryanhohoho/dinocam on PYTHONPATH and start again.") from None
        try:
            self.cam = dinolite.DinoLite()
            self.cam.start()
        except dinolite.DinoLiteError as e:
            raise SourceError(str(e)) from None

    def read(self):
        return self.cam.read()

    def close(self):
        self.cam.stop()


class SimSource:
    """A simulated chamber under a hand driven stage, with the true position of every frame.

    drive=False follows sim.sweep. drive=True holds still until move() is called,
    so the stage can be pushed around from the keyboard.
    """

    name = "simulator"
    CHUNK = 3000

    def __init__(self, chamber, um_per_px=1.05, size=(640, 512), fps=15.0, seed=0, drive=False,
                 angle_deg=1.3, start=None):
        self.chamber = chamber
        self.um_per_px = um_per_px
        self.size = size
        self.fps = fps
        self.seed = seed
        self.drive = drive
        self.slide = sim.Slide(chamber, um_per_px, angle_deg=angle_deg, seed=seed)
        self.rng = np.random.default_rng(seed + 1)
        start = start or (chamber.width_um * 0.37, chamber.height_um * 0.41)
        self.pos = np.array(start, float)
        self.vel = np.zeros(2)
        self.defocus = 0.0
        self.truth = tuple(self.pos)
        self.path = None
        self.i = 0
        self.chunks = 0

    def move(self, dx_um, dy_um):
        self.vel += (dx_um, dy_um)

    def refocus(self, delta_px):
        self.defocus = max(0.0, self.defocus + delta_px)

    def _step(self):
        if self.drive:
            step = self.vel.copy()
            self.vel *= 0.7
            margin = self.chamber.pitch_um * 0.1
            hi = (self.chamber.width_um - margin, self.chamber.height_um - margin)
            self.pos = np.clip(self.pos + step, margin, hi)
            return step
        if self.path is None or self.i >= len(self.path):
            self.path = sim.sweep(self.chamber, self.CHUNK, fps=self.fps, seed=self.seed + self.chunks,
                                  speed_um_s=190 * self.um_per_px, start=self.pos)
            self.chunks += 1
            self.i = 0
        x, y, vx, vy = self.path[self.i]
        self.i += 1
        self.pos = np.array((x, y))
        return np.array((vx, vy))

    def read(self):
        vx, vy = self._step()
        k = 0.5 / self.um_per_px   # half the frame time is exposure
        gray = self.slide.render(self.pos[0], self.pos[1], *self.size, defocus_px=self.defocus,
                                 motion_px=(-vx * k, -vy * k), rng=self.rng)
        self.truth = (float(self.pos[0]), float(self.pos[1]))
        return sim.tint(gray)

    def close(self):
        pass


def analysis_size(frame_shape, width=640):
    """Analysis frame size for a camera frame, keeping its aspect ratio and even sides."""
    h, w = frame_shape[:2]
    if w <= width:
        return w - w % 2, h - h % 2
    hh = int(round(h * width / w))
    return width, hh - hh % 2


def to_analysis(frame, size):
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if (gray.shape[1], gray.shape[0]) == size:
        return gray
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

