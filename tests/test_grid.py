import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from gridlock import chamber, grid, sim

FR = chamber.CHAMBERS["fuchs-rosenthal"]
DATA = Path(__file__).parent / "data"


def real(name):
    g = cv2.cvtColor(cv2.imread(str(DATA / name)), cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, (640, 512), interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("angle,cx,cy", [(0.6, 1000, 1100), (-7.3, 2210, 830), (21.0, 3000, 3000)])
def test_angle_and_pitch_on_sim(angle, cx, cy):
    s = sim.Slide(FR, 1.05, angle_deg=angle, seed=3)
    img = s.render(cx, cy)
    a = grid.estimate_angle(img)
    p, score = grid.estimate_pitch(img, a)
    assert math.degrees(a) == pytest.approx(angle, abs=0.05)
    assert p == pytest.approx(250 / 1.05, rel=0.005)
    assert score > 0.9


def test_real_captures_agree():
    # two dinocam captures from the lab's fuchs-rosenthal at the same magnification
    found = []
    for name in ("fr-protist.jpg", "fr-diatom.jpg"):
        img = real(name)
        a = grid.estimate_angle(img)
        p, score = grid.estimate_pitch(img, a)
        assert score > 0.9
        found.append((math.degrees(a), p))
    (a0, p0), (a1, p1) = found
    assert abs(a0 - a1) < 0.1
    assert p0 == pytest.approx(p1, rel=0.005)
    # 0.25 mm squares at about 0.53 um per px of the 640 px analysis frame... x2
    assert 225 < p0 < 245


def test_line_phase_matches_the_ruling():
    s = sim.Slide(FR, 1.05, angle_deg=3.0, seed=5, noise=2.0)
    lat = grid.Lattice(math.radians(3.0), 250 / 1.05)
    pr = grid.Projector(640, 512, lat.angle)
    for cx, cy in [(1000, 1100), (1063.7, 1201.2), (2875.5, 640.25)]:
        fu, fv = grid.measure(pr, s.render(cx, cy, rng=np.random.default_rng(0)), lat.pitch)
        assert fu.ok and fv.ok
        # the ruled line nearest the centre is at chamber x = k * pitch
        assert fu.phase == pytest.approx(grid.wrap(-cx / 1.05, lat.pitch), abs=0.6)
        assert fv.phase == pytest.approx(grid.wrap(-cy / 1.05, lat.pitch), abs=0.6)


def test_no_fix_off_the_ruling():
    s = sim.Slide(FR, 1.05, angle_deg=3.0, seed=5, organisms_per_mm2=200)
    lat = grid.Lattice(math.radians(3.0), 250 / 1.05)
    pr = grid.Projector(640, 512, lat.angle)
    fu, fv = grid.measure(pr, s.render(-2000, -2000), lat.pitch)
    assert not fu.ok and not fv.ok


def test_calibrate_takes_the_median():
    s = sim.Slide(FR, 1.05, angle_deg=-2.0, seed=1)
    frames = [s.render(500 + 37 * k, 900 + 51 * k) for k in range(3)]
    lat = grid.calibrate(frames)
    assert math.degrees(lat.angle) == pytest.approx(-2.0, abs=0.05)
    assert lat.pitch == pytest.approx(250 / 1.05, rel=0.005)


def test_calibrate_gives_up_on_blank_frames():
    blank = np.full((512, 640), 120, np.uint8)
    assert grid.calibrate([blank]) is None


def test_lattice_rotation_round_trip():
    lat = grid.Lattice(math.radians(12.0), 100.0)
    du, dv = lat.to_lattice(3.0, -4.0)
    assert lat.to_image(du, dv) == pytest.approx((3.0, -4.0))


@pytest.mark.parametrize("name", ["fr-protist.jpg", "fr-diatom.jpg"])
@pytest.mark.parametrize("box", [(0, 0, 400, 320), (120, 96, 400, 320), (240, 192, 400, 320),
                                 (0, 0, 500, 400), (100, 50, 320, 256)])
def test_small_views_never_give_half_the_pitch(name, box):
    # with two lines in view, half the pitch fits them too, so a crop either
    # finds the real pitch or nothing
    x, y, w, h = box
    crop = real(name)[y:y + h, x:x + w]
    p, _ = grid.estimate_pitch(crop, grid.estimate_angle(crop))
    assert p is None or p == pytest.approx(236.5, rel=0.005)
