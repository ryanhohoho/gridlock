import math

import numpy as np
import pytest

from gridlock import chamber, grid, sim, track

FR = chamber.CHAMBERS["fuchs-rosenthal"]
UPP = 1.05


def setup(angle=1.3, seed=11, **kw):
    s = sim.Slide(FR, UPP, angle_deg=angle, seed=seed, **kw)
    lat = grid.Lattice(math.radians(angle), FR.pitch_um / UPP)
    return s, lat


def run(s, lat, path, snap=True, rng_seed=0):
    rng = np.random.default_rng(rng_seed)
    tr = track.Tracker(lat, 640, 512, start=(path[0, 0] / UPP, path[0, 1] / UPP), snap=snap)
    errs, states = [], []
    for x, y, vx, vy in path:
        st = tr.update(s.render(x, y, motion_px=(-vx / UPP * 0.5, -vy / UPP * 0.5), rng=rng))
        states.append(st)
        if st.status != "lost":
            errs.append(math.hypot(st.u * UPP - x, st.v * UPP - y))
    return np.array(errs), states, tr


def test_dead_reckoning_follows_small_moves():
    s, lat = setup()
    steps = [(0, 0), (5, 0), (5, 0), (0, 7), (-12, 3), (20, 20), (0, 0), (30, -10)]
    pos = np.cumsum(np.array(steps, float), axis=0) + 1000
    path = np.column_stack([pos, np.zeros_like(pos)])
    errs, _, _ = run(s, lat, path, snap=False)
    assert errs.max() < 1.5


def test_grid_lock_bounds_the_error():
    s, lat = setup()
    path = sim.sweep(FR, 300, seed=4, slews=False, speed_um_s=190)
    locked, _, _ = run(s, lat, path)
    drift, _, _ = run(s, lat, path, snap=False)
    assert np.median(locked) < 1.5
    assert np.percentile(locked, 95) < 4.0
    assert np.median(drift) > 2 * np.median(locked)


def test_square_is_right_away_from_the_lines():
    s, lat = setup(angle=-4.0, seed=2)
    path = sim.sweep(FR, 250, seed=9, slews=False, speed_um_s=190)
    _, states, _ = run(s, lat, path)
    p = FR.pitch_um
    checked = wrong = 0
    for (x, y, _, _), st in zip(path, states):
        # within a few um of a line the square is genuinely ambiguous
        if min(x % p, p - x % p, y % p, p - y % p) < 5:
            continue
        checked += 1
        if (math.floor(st.u * UPP / p), math.floor(st.v * UPP / p)) != (math.floor(x / p), math.floor(y / p)):
            wrong += 1
    assert checked > 150 and wrong == 0


def test_sensor_dust_does_not_pin_the_motion():
    # specks on the sensor stay put while the slide moves, which pulls plain phase
    # correlation towards zero shift. with the static average removed, plain dead
    # reckoning should drift about the same with or without them
    path = sim.sweep(FR, 120, seed=6, slews=False, speed_um_s=190)
    clean, _, _ = run(*setup(), path, snap=False)
    dusty, _, _ = run(*setup(dust=25), path, snap=False)
    assert np.median(dusty) < 1.3 * np.median(clean) + 0.5


def test_lost_then_relocalized_from_keyframes():
    s, lat = setup(seed=5)
    rng = np.random.default_rng(1)
    tr = track.Tracker(lat, 640, 512, start=(1500 / UPP, 1500 / UPP))
    # wander a little so there are keyframes around here
    for k in range(40):
        x, y = 1500 + 6 * k, 1500 + 3 * k
        tr.update(s.render(x, y, rng=rng))
    noise = np.random.default_rng(2)
    statuses = [tr.update(noise.integers(0, 255, (512, 640), dtype=np.uint8)).status for _ in range(5)]
    assert statuses[-1] == "lost"
    # come back somewhere already seen, a bit off the old path
    x, y = 1600, 1530
    st = tr.update(s.render(x, y, rng=rng))
    assert st.status == "relocated"
    assert math.hypot(st.u * UPP - x, st.v * UPP - y) < 3.0


def test_keyframes_stay_capped(monkeypatch):
    monkeypatch.setattr(track, "MAX_KEYFRAMES", 5)
    s, lat = setup()
    path = sim.sweep(FR, 120, seed=3, slews=False, speed_um_s=600)
    _, _, tr = run(s, lat, path)
    assert len(tr.keyframes) <= 5


def test_first_line_is_taken_from_anywhere():
    s, lat = setup()
    x, y = 1130.0, 1380.0
    tr = track.Tracker(lat, 640, 512)
    st = tr.update(s.render(x, y))
    assert st.locked == (True, True) and not st.conflict
    p = lat.pitch
    # the position inside the square now matches, only whole squares are unknown
    assert grid.wrap(st.u - x / UPP, p) == pytest.approx(0, abs=1.5)
    assert grid.wrap(st.v - y / UPP, p) == pytest.approx(0, abs=1.5)
