import numpy as np

from gridlock import chamber, sim

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def test_same_view_renders_the_same_without_noise():
    s = sim.Slide(FR, 1.05, seed=2, noise=0)
    assert np.array_equal(s.render(1200, 900), s.render(1200, 900))


def test_organisms_stay_put_between_views():
    # the spatial hash has to give the same organisms whichever view asks first
    a = sim.Slide(FR, 1.05, seed=4)
    b = sim.Slide(FR, 1.05, seed=4)
    b.render(3000, 3000)
    assert np.array_equal(a.organisms(0, 0, 500, 500), b.organisms(0, 0, 500, 500))


def test_shifted_view_is_shifted_content():
    s = sim.Slide(FR, 1.0, angle_deg=0.0, seed=7, noise=0, vignette=0)
    a = s.render(1000, 1000).astype(int)
    b = s.render(1010, 1000).astype(int)
    # moving the view 10 um right moves the content 10 px left
    assert np.abs(a[100:400, 110:500] - b[100:400, 100:490]).mean() < 2.0


def test_to_pixel_puts_the_centre_in_the_middle():
    s = sim.Slide(FR, 1.05, angle_deg=13.0)
    assert s.to_pixel(500, 700, 500, 700, 640, 512) == (319.5, 255.5)


def test_sweep_stays_on_the_ruling():
    path = sim.sweep(FR, 3000, seed=1)
    assert path.shape == (3000, 4)
    m = FR.pitch_um
    assert path[:, 0].min() > -m and path[:, 0].max() < FR.width_um + m
    assert path[:, 1].min() > -m and path[:, 1].max() < FR.height_um + m
    # positions follow from the steps
    assert np.allclose(path[1:, :2], path[:-1, :2] + path[:-1, 2:])
