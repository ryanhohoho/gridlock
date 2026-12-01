"""The live window: calibrate on the ruling, anchor to a square, then count.

App holds everything that does not need a window, so it can be driven frame by
frame from tests. run() is the OpenCV loop around it.
"""

import ctypes
import math
import os
import subprocess
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from . import coverage, grid, overlay, sources, track
from .position import Position

CALIBRATE_EVERY = 8       # frames between calibration attempts
CALIBRATE_FRAMES = 4      # frames each attempt looks at
PANEL = 0.3               # of the window width, for the map and the tallies

# arrow key codes from cv2.waitKeyEx on macos, linux and windows
ARROWS = {
    63232: (0, -1), 63233: (0, 1), 63234: (-1, 0), 63235: (1, 0),
    65362: (0, -1), 65364: (0, 1), 65361: (-1, 0), 65363: (1, 0),
    2490368: (0, -1), 2621440: (0, 1), 2424832: (-1, 0), 2555904: (1, 0),
}
DRIVE = {ord("i"): (0, -1), ord("k"): (0, 1), ord("j"): (-1, 0), ord("l"): (1, 0)}
ENTER = (13, 10)
BACKSPACE = (8, 127)
ESC = 27

KEYS = "[click] mark  [right click] remove  [1-9] kind  [d] done  [u] undo  [space] capture  [r] report  [q] quit"


class App:
    def __init__(self, source, session, plan=(), analysis_width=640, threaded=False):
        self.source = source
        self.session = session
        self.chamber = session.chamber
        self.plan = list(plan)
        self.analysis_width = analysis_width
        self.coverage = coverage.Coverage(self.chamber)
        self.size = None                  # analysis frame (w, h)
        self.lattice = None
        self.tracker = None
        self.position = None
        self.state = None
        self.mode = "calibrate"           # calibrate, lock, anchor, count
        self.typed = ""
        self.anchored = False
        self.kind = 0
        self.locked_once = [False, False]
        self.recent = deque(maxlen=CALIBRATE_FRAMES)
        self.frames = 0
        self.frame = None
        self.msg, self.msg_t = "", 0.0
        self.panel = None
        self.view_px = (0, 0)               # size of the live view in the window
        self._marks = None                # cached (n, 3) array for the map
        # a calibration takes most of a second, so the window runs it on a worker
        # thread and keeps showing frames. tests run it inline to stay repeatable
        self._pool = ThreadPoolExecutor(1) if threaded else None
        self._pending = None

    # frames

    def step(self, frame):
        """Feeds one camera frame through calibration or tracking."""
        self.frame = frame
        self.frames += 1
        if self.size is None:
            self.size = sources.analysis_size(frame.shape, self.analysis_width)
        gray = sources.to_analysis(frame, self.size)
        if self.mode == "calibrate":
            self._calibrate(gray)
            return
        self.state = self.tracker.update(gray)
        st = self.state
        for k in (0, 1):
            self.locked_once[k] |= bool(st.locked[k])
        if self.mode == "lock" and all(self.locked_once):
            self.mode = "anchor"
            if hasattr(self.source, "truth"):
                self._anchor_to_truth()
        if self.mode == "count" and st.status != "lost" and st.sharp:
            self.coverage.add_view(self.position.view_corners(st.u, st.v, *self.size))

    def _calibrate(self, gray):
        if self.frames % 2 == 0:
            self.recent.append(gray)
        if self._pending is not None:
            if not self._pending.done():
                return
            lattice, self._pending = self._pending.result(), None
        else:
            if self.frames % CALIBRATE_EVERY or len(self.recent) < CALIBRATE_FRAMES:
                return
            if self._pool is not None:
                self._pending = self._pool.submit(grid.calibrate, list(self.recent))
                return
            lattice = grid.calibrate(list(self.recent))
        if lattice is None:
            return
        self.lattice = lattice
        self.tracker = track.Tracker(lattice, *self.size)
        self.position = Position(self.chamber, lattice)
        self.locked_once = [False, False]
        self.mode = "lock"
        self.say(f"grid found, {self.position.um_per_px:.3f} um/px, "
                 f"turned {np.degrees(lattice.angle):.2f} deg")

    def _anchor_to_truth(self):
        # the simulator knows where it is, so a demo can skip typing the square
        st = self.state
        p = self.chamber.pitch_um
        x, y = self.source.truth
        self.position.anchor(st.u, st.v, int(x // p), int(y // p))
        self.mode, self.anchored = "count", True

    def recalibrate(self):
        self.mode = "calibrate"
        self._pending = None
        self.recent.clear()
        self.tracker = None
        self.state = None
        self.anchored = False
        self.say("looking for the grid again")

    # where things are

    def here(self):
        """Chamber um of the view centre, or None before anchoring or while lost."""
        st = self.state
        if self.mode != "count" or st is None or st.status == "lost":
            return None
        return self.position.um(st.u, st.v)

    def next_target(self):
        done = set(self.session.done)
        for t in self.plan:
            if t.label not in done:
                return t
        return None

    def view_to_um(self, ax, ay):
        st = self.state
        return self.position.image_to_um(ax, ay, st.u, st.v, *self.size)

    def um_to_view(self, x, y):
        st = self.state
        return self.position.um_to_image(x, y, st.u, st.v, *self.size)

    # input

    def click(self, ax, ay, button):
        """A click at analysis frame pixel (ax, ay). button is left or right."""
        if self.here() is None:
            self.say("place marks once the position is known")
            return
        x, y = self.view_to_um(ax, ay)
        if button == "right":
            m = self.session.remove_near(x, y)
            self.say(f"removed a {m.kind}" if m else "no mark there")
        else:
            m = self.session.add(x, y, self.session.kinds[self.kind])
            if m is None:
                self.say("already marked, or outside the ruled area")
        self._marks = None

    def key(self, k):
        """Handles one key. Returns False to quit."""
        if self.mode == "anchor":
            return self._type(k)
        if k < 256 and ord("A") <= k <= ord("Z"):  # caps lock on still works
            k += 32
        if k in (ord("q"), ESC):
            return False
        if k in ARROWS and self.mode == "count":
            self.position.nudge(*ARROWS[k])
            self.say("moved the readout by one square")
        elif k in DRIVE and getattr(self.source, "drive", False):
            dx, dy = DRIVE[k]
            self.source.move(dx * 40.0, dy * 40.0)
        elif k in (ord(","), ord(".")) and getattr(self.source, "drive", False):
            self.source.refocus(1.0 if k == ord(",") else -1.0)
        elif ord("1") <= k <= ord("9"):
            i = k - ord("1")
            if i < len(self.session.kinds):
                self.kind = i
                self.say(f"marking {self.session.kinds[i]}")
        elif k == ord("d"):
            self.finish()
        elif k == ord("u"):
            m = self.session.undo()
            self._marks = None
            self.say(f"took back a {m.kind}" if m else "nothing to undo")
        elif k == ord("a") and self.mode == "count":
            self.mode, self.typed = "anchor", ""
        elif k == ord("g"):
            self.recalibrate()
        elif k == ord("r"):
            print(self.session.save_report(), end="", flush=True)
            self.say("report saved")
        elif k in (ord(" "), ord("c")):
            self.capture()
        elif k == ord("o"):
            opener = "open" if sys.platform == "darwin" else "xdg-open"
            subprocess.run([opener, self.session.folder], check=False)
        return True

    def _type(self, k):
        if k == ESC:
            # backs out of a re-anchor, the first anchor has nothing to go back to
            self.mode = "count" if self.anchored else "anchor"
            self.typed = ""
            return True
        if k in BACKSPACE:
            self.typed = self.typed[:-1]
        elif k in ENTER:
            label = self.typed or "A1"
            try:
                col, row = self.chamber.parse(label)
            except ValueError as e:
                self.say(str(e))
                self.typed = ""
                return True
            st = self.state
            self.position.anchor(st.u, st.v, col, row)
            self.mode, self.typed, self.anchored = "count", "", True
            self.say(f"on {self.chamber.label(col, row)}")
        elif k < 128 and chr(k).isalnum() and len(self.typed) < 6:
            self.typed += chr(k).upper()
        return True

    def finish(self):
        """d: the current square is counted, or the field under the frame is."""
        here = self.here()
        if here is None:
            self.say("the position is not known right now")
            return
        x, y = here
        if self.session.field_um is None:
            col, row = self.session.square_of(x, y)
            on = self.session.toggle_square(col, row)
            label = self.chamber.label(col, row)
            self.say(f"{label} done" if on else f"{label} not done")
            return
        t = self.next_target()
        if t is not None and self.plan:
            if not coverage.reached(t, x, y, self.chamber):
                self.say(f"not at {t.label} yet")
                return
            self.session.finish_field(t.x_um, t.y_um, t.label)
        else:
            self.session.finish_field(x, y, f"field {len(self.session.done) + 1}")
        self.say(f"{self.session.done[-1]} done")

    def capture(self):
        if self.frame is None:
            return
        folder = os.path.join(self.session.folder, "captures")
        os.makedirs(folder, exist_ok=True)
        name = self.session.next_capture_name()
        if not cv2.imwrite(os.path.join(folder, name), self.frame):
            self.say(f"could not write to {folder}")
            return
        here = self.here()
        st = self.state
        x, y = here if here else (float("nan"), float("nan"))
        square = self.chamber.label(*self.session.square_of(x, y)) if here else ""
        self.session.add_capture(name, x, y, square, st.focus if st else 0.0, here is not None)
        self.say(f"saved {name}" + (f" at {square}" if square else ", position unknown"))

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False, cancel_futures=True)
        self.source.close()

    def say(self, msg):
        self.msg, self.msg_t = msg, time.time()

    # drawing

    def render(self, win_w, win_h):
        """The window image: live view on the left, map and tallies on the right."""
        pw = max(220, int(win_w * PANEL))
        vw, vh = win_w - pw, win_h
        canvas = np.zeros((win_h, win_w, 3), np.uint8)
        if self.frame is not None:
            fh, fw = self.frame.shape[:2]
            fit = min(vw / fw, vh / fh)
            dw, dh = max(1, int(fw * fit)), max(1, int(fh * fit))
            canvas[:dh, :dw] = cv2.resize(self.frame, (dw, dh), interpolation=cv2.INTER_AREA)
            self.view_px = (dw, dh)
            self._draw_view(canvas[:dh, :dw], dw / self.size[0])
        self._draw_panel(canvas[:, vw:])
        return canvas

    def _draw_view(self, view, s):
        """Overlays on the live view. s is display px per analysis px."""
        w, h = self.size
        c = ((w - 1) / 2 * s, (h - 1) / 2 * s)
        here = self.here()
        if here is not None:
            p = self.chamber.pitch_um
            col, row = self.session.square_of(*here)
            corners = [(col * p, row * p), ((col + 1) * p, row * p), ((col + 1) * p, (row + 1) * p),
                       (col * p, (row + 1) * p)]
            done = self.chamber.label(col, row) in self.session.done
            overlay.quad(view, [self._vpx(x, y, s) for x, y in corners], overlay.GREEN if done else overlay.WHITE)
            self._draw_field(view, s)
            self._draw_marks(view, s)
        t = self.next_target()
        reached = here is not None and t is not None and coverage.reached(t, *here, self.chamber)
        colour = overlay.GREEN if reached else overlay.YELLOW
        cv2.drawMarker(view, (int(c[0]), int(c[1])), colour, cv2.MARKER_CROSS, 24, 1, cv2.LINE_AA)
        scale = max(0.45, 0.55 * view.shape[1] / 900)
        overlay.band(view, [self._status_line(), KEYS], scale)
        prompt = self._prompt(here, t, reached)
        if prompt:
            overlay.text(view, prompt, (10, view.shape[0] - 46), scale * 1.15, overlay.YELLOW, 2)
        if self.msg and time.time() - self.msg_t < 3:
            overlay.text(view, self.msg, (10, view.shape[0] - 16), scale, overlay.WHITE)

    def _vpx(self, x, y, s):
        ax, ay = self.um_to_view(x, y)
        return ax * s, ay * s

    def _draw_field(self, view, s):
        fu = self.session.field_um
        if fu is None:
            return
        t = self.next_target()
        cx, cy = (t.x_um, t.y_um) if t is not None else self.here()
        fw, fh = fu
        pts = [(cx - fw / 2, cy - fh / 2), (cx + fw / 2, cy - fh / 2), (cx + fw / 2, cy + fh / 2),
               (cx - fw / 2, cy + fh / 2)]
        overlay.quad(view, [self._vpx(x, y, s) for x, y in pts], overlay.YELLOW, 2)

    def _draw_marks(self, view, s):
        st = self.state
        xs, ys = zip(*self.position.view_corners(st.u, st.v, *self.size))
        r = max(4, int(5 * s / 0.8))
        for m in self.session.marks_near(min(xs), min(ys), max(xs), max(ys)):
            px, py = self._vpx(m.x_um, m.y_um, s)
            colour = overlay.KIND_COLOURS[self.session.kinds.index(m.kind) % len(overlay.KIND_COLOURS)]
            cv2.circle(view, (int(px), int(py)), r, colour, 2, cv2.LINE_AA)

    def _status_line(self):
        if self.mode == "calibrate":
            return "looking for the ruled grid"
        st = self.state
        if st is None:
            return ""
        lock = ("x" if st.locked[0] else "-") + ("y" if st.locked[1] else "-")
        here = self.here()
        where = "lost" if st.status == "lost" else "not anchored"
        if here is not None:
            sq = self.chamber.label(*self.session.square_of(*here)) or "outside"
            where = f"{sq}  x {here[0]:.0f}  y {here[1]:.0f} um"
        kind = self.session.kinds[self.kind]
        return f"{where}   lock {lock}   focus {st.focus * 100:.0f}%   marking {kind}"

    def _prompt(self, here, t, reached):
        if self.mode == "calibrate":
            return "Focus on the ruled lines and hold still"
        if self.mode == "lock":
            return "Move over a line crossing so both directions lock"
        if self.mode == "anchor":
            return f"Square under the cross (like C12): {self.typed}_   Enter = A1"
        if self.state.status == "lost":
            return "Lost. Move back over a square that was already viewed"
        if not self.state.sharp:
            return "Out of focus, coverage paused"
        if t is None:
            return "Plan finished, press r for the report" if self.plan else ""
        if reached:
            return f"On {t.label}. Count it, then press d"
        return f"Next {t.label}: {coverage.directions(t, *here, self.chamber)}"

    def _draw_panel(self, panel):
        ph, pw = panel.shape[:2]
        mh = min(ph // 2, pw)
        if self.panel is None or self.panel.size != (pw, mh):
            self.panel = overlay.MapPanel(self.chamber, pw, mh)
        if self._marks is None:
            kinds = self.session.kinds
            self._marks = np.array([(m.x_um, m.y_um, kinds.index(m.kind)) for m in self.session.marks],
                                   np.float32).reshape(-1, 3)
        done = {self.chamber.parse(lab) for lab in self.session.done if self.session.field_um is None}
        st = self.state
        foot = None
        if self.here() is not None:
            foot = self.position.view_corners(st.u, st.v, *self.size)
        panel[:mh] = self.panel.draw(self.coverage.fractions(), done, self.plan, self.next_target(), foot,
                                     self._marks, self.session.field_um)
        panel[mh:] = overlay.DARK
        scale = 0.5 * min(1.3, pw / 300)
        y = mh + int(30 * scale / 0.5)
        for line in self._tallies():
            overlay.plain(panel, line, (10, y), scale)
            y += int(24 * scale / 0.5)

    def _tallies(self):
        s = self.session
        n = len(s.done)
        unit = ("field" if s.field_um else "square") + ("" if n == 1 else "s")
        lines = [f"{n} {unit} done, {self.coverage.total() * 100:.1f}% of the grid seen"]
        if self.plan:
            lines.append(f"plan {sum(t.label in s.done for t in self.plan)} of {len(self.plan)}, seed {s.seed}")
        for r in s.report():
            if "per_ml" in r:
                lines.append(f"{r['kind']}: {r['count']}, {per_ml(r['per_ml'])} per mL")
                lines.append(f"  {round(s.conf * 100)}% CI {per_ml(r['low'])} to {per_ml(r['high'])}")
                if r.get("p_clumped", 1.0) < 0.05:
                    lines.append("  clumped, mix the sample")
            else:
                lines.append(f"{r['kind']}: {r['marked']} marked, none done yet")
        return lines


def per_ml(v):
    # three significant figures with thousands separators, easier to copy than 2.4e+05
    if v == 0:
        return "0"
    mag = int(math.floor(math.log10(abs(v))))
    return f"{round(v, 2 - mag):,.{max(0, 2 - mag)}f}"


# opencv's cocoa window autoreleases every image it shows, and a python loop
# never drains an autorelease pool, so one is pushed and popped per frame
try:
    _objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
    _objc.objc_autoreleasePoolPush.restype = ctypes.c_void_p
    _objc.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]
except OSError:
    _objc = None


def pool_push():
    return _objc.objc_autoreleasePoolPush() if _objc else None


def pool_pop(pool):
    if _objc and pool:
        _objc.objc_autoreleasePoolPop(pool)


def run(app, title="gridlock", size=(1400, 820), max_frames=None):
    cv2.setNumThreads(1)
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(title, *size)
    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x, y, "left"))
        elif event == cv2.EVENT_RBUTTONDOWN:
            clicks.append((x, y, "right"))

    cv2.setMouseCallback(title, on_mouse)
    period = 1.0 / app.source.fps if isinstance(app.source, (sources.SimSource, sources.VideoSource)) else 0.0
    rect, rect_t, pool, n = size, 0.0, None, 0
    next_t = time.perf_counter()
    try:
        while max_frames is None or n < max_frames:
            pool_pop(pool)
            pool = pool_push()
            frame = app.source.read()
            if frame is None:
                break
            app.step(frame)
            n += 1
            now = time.perf_counter()
            # asking cocoa for the window size is slow, twice a second is plenty
            if now - rect_t > 0.5:
                try:
                    _, _, ww, wh = cv2.getWindowImageRect(title)
                    rect = (ww, wh) if ww > 0 and wh > 0 else rect
                except cv2.error:
                    pass
                rect_t = now
            canvas = app.render(*rect)
            dw, dh = app.view_px
            for x, y, button in clicks:
                if x < dw and y < dh:
                    k = dw / app.size[0]
                    app.click(x / k, y / k, button)
            clicks.clear()
            cv2.imshow(title, canvas)
            wait = max(1, int((next_t + period - time.perf_counter()) * 1000)) if period else 1
            next_t = max(next_t + period, time.perf_counter() - period)
            k = cv2.waitKeyEx(wait)
            if k != -1 and not app.key(k):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        pool_pop(pool)
        cv2.destroyAllWindows()
        app.close()
    return n
