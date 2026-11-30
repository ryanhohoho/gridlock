import pytest

from gridlock import chamber, coverage

FR = chamber.CHAMBERS["fuchs-rosenthal"]


def box(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def test_view_covers_the_right_squares():
    cov = coverage.Coverage(FR)
    # exactly square B2 (col 1, row 1)
    cov.add_view(box(250, 250, 500, 500))
    f = cov.fractions()
    assert f[1, 1] == pytest.approx(1.0)
    assert f[0, 0] == 0 and f[1, 2] == 0
    assert cov.fraction(1, 1) == pytest.approx(1.0)


def test_half_a_square():
    cov = coverage.Coverage(FR)
    cov.add_view(box(250, 250, 375, 500))
    assert cov.fraction(1, 1) == pytest.approx(0.5, abs=0.07)


def test_overlap_does_not_double_count():
    cov = coverage.Coverage(FR)
    for _ in range(3):
        cov.add_view(box(0, 0, 250, 250))
    assert cov.total() == pytest.approx(1 / (16 * 16))


def test_random_squares_are_distinct_and_repeatable():
    a = coverage.random_squares(FR, 10, seed=42)
    b = coverage.random_squares(FR, 10, seed=42)
    assert [t.label for t in a] == [t.label for t in b]
    assert len({t.label for t in a}) == 10
    with pytest.raises(ValueError):
        coverage.random_squares(FR, 257, seed=1)


def test_random_fields_fit_and_do_not_overlap():
    fields = coverage.random_fields(FR, 10, (450, 450), seed=3)
    for t in fields:
        assert 225 <= t.x_um <= FR.width_um - 225
        assert 225 <= t.y_um <= FR.height_um - 225
    for i, a in enumerate(fields):
        for b in fields[i + 1:]:
            assert abs(a.x_um - b.x_um) >= 450 or abs(a.y_um - b.y_um) >= 450


def test_too_many_fields_is_an_error():
    with pytest.raises(ValueError, match="non-overlapping"):
        coverage.random_fields(FR, 200, (450, 450), seed=3)


def test_reached_and_directions():
    sq = coverage.random_squares(FR, 1, seed=0)[0]
    assert coverage.reached(sq, sq.x_um, sq.y_um, FR)
    assert not coverage.reached(sq, sq.x_um + 250, sq.y_um, FR)
    x = sq.x_um - 2 * FR.pitch_um
    y = sq.y_um + FR.pitch_um
    assert coverage.directions(sq, x, y, FR) == "2 right, 1 up"
    f = coverage.Target("field", 1000, 1000, 4, 4, "field 1")
    assert coverage.directions(f, 880, 1040, FR) == "120 um right, 40 um up"
    assert coverage.reached(f, 1010, 1010, FR)
