import os
import time

import numpy as np
import pytest

from gridlock import app, chamber, coverage, session, sources

FR = chamber.CHAMBERS["fuchs-rosenthal"]


class NoTruth:
    """A simulator that hides its position, like a real camera."""

    def __init__(self, sim):
        self.sim = sim
        self.fps = sim.fps

    def read(self):
        return self.sim.read()

    def close(self):
        pass


def start(tmp_path, source=None, plan=(), **kw):
    src = source or sources.SimSource(FR, seed=5, drive=True, start=(1130.0, 1380.0))
    s = session.Session(FR, str(tmp_path / "s"), **kw)
    return app.App(src, s, plan=plan)


def run_until(a, mode, limit=80):
    for _ in range(limit):
        a.step(a.source.read())
        if a.mode == mode:
            return
    raise AssertionError(f"still in {a.mode} after {limit} frames")


def test_calibrates_and_anchors_itself_in_the_simulator(tmp_path):
    a = start(tmp_path)
    run_until(a, "count")
    assert a.position.um_per_px == pytest.approx(1.05, rel=0.01)
    x, y = a.here()
    tx, ty = a.source.truth
    assert abs(x - tx) < 3 and abs(y - ty) < 3


def test_typed_anchor(tmp_path):
    sim = sources.SimSource(FR, seed=5, drive=True, start=(1130.0, 1380.0))
    a = start(tmp_path, NoTruth(sim))
    run_until(a, "anchor")
    for ch in "f6":
        a.key(ord(ch))
    assert a.typed == "F6"
    a.key(13)
    assert a.mode == "count"
    # 1130, 1380 um is column 5, row 6, so F5. the typed F6 is one column out
    col, row = a.session.square_of(*a.here())
    assert (col, row) == (5, 5)
    a.key(63234)            # left arrow moves the readout back a column
    assert a.session.square_of(*a.here()) == (4, 5)


def test_bad_label_is_refused(tmp_path):
    sim = sources.SimSource(FR, seed=5, drive=True, start=(1130.0, 1380.0))
    a = start(tmp_path, NoTruth(sim))
    run_until(a, "anchor")
    for ch in "z99":
        a.key(ord(ch))
    a.key(13)
    assert a.mode == "anchor" and "outside" in a.msg


def test_click_lands_on_the_organism(tmp_path):
    a = start(tmp_path)
    run_until(a, "count")
    for _ in range(3):
        a.step(a.source.read())
    slide, (cx, cy) = a.source.slide, a.source.truth
    w, h = a.size
    half = 0.4 * min(w, h) * 1.05
    org = slide.organisms(cx - half, cy - half, cx + half, cy + half)
    assert len(org), "seed 5 should have organisms in view"
    ox, oy = org[0, 0], org[0, 1]
    px, py = slide.to_pixel(ox, oy, cx, cy, w, h)
    a.click(px, py, "left")
    m = a.session.marks[-1]
    assert abs(m.x_um - ox) < 3 and abs(m.y_um - oy) < 3
    a.click(px + 1, py, "left")
    assert len(a.session.marks) == 1
    a.click(px, py, "right")
    assert not a.session.marks


def test_done_and_report(tmp_path):
    a = start(tmp_path)
    run_until(a, "count")
    a.click(320, 256, "left")
    a.key(ord("d"))
    assert len(a.session.done) == 1
    a.key(ord("r"))
    assert os.path.exists(tmp_path / "s" / "report.txt")
    a.key(ord("d"))
    assert a.session.done == []


def test_marks_need_a_position(tmp_path):
    a = start(tmp_path)
    a.step(a.source.read())
    a.click(100, 100, "left")
    assert not a.session.marks and "position" in a.msg


def test_field_plan(tmp_path):
    plan = coverage.random_fields(FR, 3, (450, 450), seed=2)
    a = start(tmp_path, plan=plan, field_um=(450, 450))
    run_until(a, "count")
    t = a.next_target()
    a.key(ord("d"))
    assert a.session.done == [] and "not at" in a.msg
    x, y = a.here()
    steps = 0
    while not coverage.reached(t, *(a.here() or (0, 0)), FR) and steps < 400:
        x, y = a.here() or a.source.truth
        d = np.array((t.x_um - x, t.y_um - y))
        a.source.move(*(d / max(1.0, np.linalg.norm(d) / 30.0) * 0.3))
        a.step(a.source.read())
        steps += 1
    a.key(ord("d"))
    assert a.session.done == [t.label]
    assert a.next_target() is plan[1]


def test_capture_writes_the_full_frame(tmp_path):
    a = start(tmp_path)
    run_until(a, "count")
    a.key(ord(" "))
    c = a.session.captures[0]
    assert os.path.exists(tmp_path / "s" / "captures" / c.file)
    assert c.locked and c.square


@pytest.mark.parametrize("size", [(1400, 820), (900, 600), (640, 900)])
def test_render_in_every_mode(tmp_path, size):
    a = start(tmp_path, kinds=("ciliate", "flagellate"))
    a.step(a.source.read())
    assert a.render(*size).shape == (size[1], size[0], 3)
    run_until(a, "count")
    a.click(300, 200, "left")
    a.key(ord("2"))
    a.click(330, 260, "left")
    a.key(ord("d"))
    img = a.render(*size)
    assert img.shape == (size[1], size[0], 3)
    assert img.std() > 5


def test_per_ml_format():
    assert app.per_ml(0) == "0"
    assert app.per_ml(241234.5) == "241,000"
    assert app.per_ml(49512.0) == "49,500"
    assert app.per_ml(12.34) == "12.3"
    assert app.per_ml(0.012345) == "0.0123"


def test_threaded_calibration_keeps_frames_coming(tmp_path):
    src = sources.SimSource(FR, seed=5, drive=True, start=(1130.0, 1380.0))
    s = session.Session(FR, str(tmp_path / "s"))
    a = app.App(src, s, threaded=True)
    t0 = time.perf_counter()
    while a.mode == "calibrate" and time.perf_counter() - t0 < 20:
        t = time.perf_counter()
        a.step(src.read())
        # a frame never waits on the calibration
        assert time.perf_counter() - t < 0.15
    assert a.mode != "calibrate"
    a.close()
