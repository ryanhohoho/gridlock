import math

import pytest

from gridlock import stats

# 95% garwood intervals, from chi2.ppf(0.025, 2n) / 2 and chi2.ppf(0.975, 2n + 2) / 2
TABLE = {
    0: (0.0, 3.6889),
    1: (0.0253, 5.5716),
    2: (0.2422, 7.2247),
    5: (1.6235, 11.6683),
    10: (4.7954, 18.3904),
    30: (20.2409, 42.8269),
    100: (81.3640, 121.6268),
}


@pytest.mark.parametrize("n", sorted(TABLE))
def test_matches_the_table(n):
    lo, hi = stats.poisson_ci(n)
    assert lo == pytest.approx(TABLE[n][0], abs=1e-3)
    assert hi == pytest.approx(TABLE[n][1], abs=1e-3)


def test_gamma_p_against_closed_forms():
    # P(1, x) = 1 - exp(-x), and P(0.5, x) = erf(sqrt(x))
    for x in (0.1, 1.0, 3.0, 12.0):
        assert stats.gamma_p(1, x) == pytest.approx(1 - math.exp(-x), rel=1e-12)
        assert stats.gamma_p(0.5, x) == pytest.approx(math.erf(math.sqrt(x)), rel=1e-10)


def test_wider_at_higher_confidence():
    lo95, hi95 = stats.poisson_ci(7, 0.95)
    lo99, hi99 = stats.poisson_ci(7, 0.99)
    assert lo99 < lo95 and hi99 > hi95


def test_density_per_ml():
    # 12 cells over 8 fuchs-rosenthal squares of 0.0125 uL each = 0.1 uL
    est, lo, hi = stats.density(12, 8 * 0.0125e-3)
    assert est == pytest.approx(120000)
    assert lo < est < hi


def test_bad_inputs():
    with pytest.raises(ValueError):
        stats.poisson_ci(2.5)
    with pytest.raises(ValueError, match="mark at least one square"):
        stats.density(3, 0)
