"""Exact Poisson intervals for counts, and densities per mL from them.

The interval is the Garwood one, from the chi-square relation, solved here
through the regularized incomplete gamma function so nothing beyond the
standard library is needed.
"""

import math


def gamma_p(a, x):
    """Regularized lower incomplete gamma P(a, x)."""
    if x <= 0:
        return 0.0
    if x < a + 1:
        # series
        term = total = 1.0 / a
        n = a
        for _ in range(1000):
            n += 1
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return total * math.exp(-x + a * math.log(x) - math.lgamma(a))
    return 1.0 - gamma_q_cf(a, x)


def gamma_q_cf(a, x):
    # continued fraction for Q(a, x), modified lentz
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def _solve(f, target, lo, hi):
    # f rises with mu, so plain bisection
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-12 * max(1.0, hi):
            break
    return 0.5 * (lo + hi)


def poisson_ci(n, conf=0.95):
    """Exact two sided interval for the mean of a Poisson count n."""
    if n < 0 or int(n) != n:
        raise ValueError(f"a count has to be a whole number, got {n}")
    alpha = 1.0 - conf
    hi_bound = n + 20.0 * math.sqrt(n + 1) + 20.0
    # upper: P(X <= n | mu) = alpha / 2, which is P(n + 1, mu) = 1 - alpha / 2
    upper = _solve(lambda mu: gamma_p(n + 1, mu), 1 - alpha / 2, 0.0, hi_bound)
    # lower: P(X >= n | mu) = alpha / 2, which is P(n, mu) = alpha / 2
    lower = 0.0 if n == 0 else _solve(lambda mu: gamma_p(n, mu), alpha / 2, 0.0, hi_bound)
    return lower, upper


def density(n, volume_ml, conf=0.95):
    """Count per mL with its exact interval, as (estimate, low, high)."""
    if volume_ml <= 0:
        raise ValueError("no volume counted yet, mark at least one square as done")
    lo, hi = poisson_ci(n, conf)
    return n / volume_ml, lo / volume_ml, hi / volume_ml


def dispersion(counts):
    """Index of dispersion test for counts per square.

    Returns (index, p_clumped, p_even). The index is the variance over the mean and
    is near 1 for a well mixed sample. A small p_clumped means the organisms are
    clumped (badly mixed chamber, or colonies counted as single cells), so the
    Poisson interval is too narrow.
    """
    n = len(counts)
    if n < 2:
        return None
    mean = sum(counts) / n
    if mean == 0:
        return None
    stat = sum((c - mean) ** 2 for c in counts) / mean
    df = n - 1
    below = gamma_p(df / 2, stat / 2)
    return stat / df, 1.0 - below, below
