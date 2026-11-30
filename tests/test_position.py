import pytest

from gridlock import chamber, grid, position

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def make(angle=0.007, pitch=236.0):
    return position.Position(FR, grid.Lattice(angle, pitch))


def test_anchor_sets_the_square():
    pos = make()
    pos.anchor(-30.0, 500.0, 5, 3)
    assert pos.square(-30.0, 500.0) == (5, 3)
    # one pitch further right is the next column
    assert pos.square(-30.0 + pos.pitch, 500.0) == (6, 3)


def test_nudge_moves_by_whole_squares():
    pos = make()
    pos.anchor(10.0, 10.0, 2, 2)
    pos.nudge(1, -1)
    assert pos.square(10.0, 10.0) == (3, 1)


def test_um_scale():
    pos = make(pitch=200.0)
    assert pos.um_per_px == pytest.approx(1.25)
    x0, y0 = pos.um(0.0, 0.0)
    x1, y1 = pos.um(200.0, 0.0)
    assert x1 - x0 == pytest.approx(250.0)
    assert y1 == pytest.approx(y0)


@pytest.mark.parametrize("angle", [-0.03, 0.0, 0.012])
def test_image_round_trip(angle):
    pos = make(angle=angle)
    pos.anchor(300.0, -120.0, 7, 9)
    w, h = 640, 480
    for px, py in ((0, 0), (639, 0), (320, 240), (12.5, 470.25)):
        x, y = pos.image_to_um(px, py, 300.0, -120.0, w, h)
        bx, by = pos.um_to_image(x, y, 300.0, -120.0, w, h)
        assert (bx, by) == pytest.approx((px, py), abs=1e-6)


def test_view_corners_span_the_frame():
    pos = make(angle=0.0, pitch=250.0)   # 1 um per px
    corners = pos.view_corners(0.0, 0.0, 641, 481)
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    assert max(xs) - min(xs) == pytest.approx(640.0)
    assert max(ys) - min(ys) == pytest.approx(480.0)
