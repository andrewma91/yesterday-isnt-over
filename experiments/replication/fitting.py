import heapq
import itertools
from dataclasses import dataclass
from functools import cache

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.special import gammaln


def request_law(w, k, left, weights):
    pi = np.zeros(k + 1)
    pi[left : left + len(weights)] = weights
    m = np.arange(k + 1)
    z = (m + 1) / w * np.r_[pi[1:], 0.0]
    rho = (1 - m / w) * pi + z
    q = np.where(m < left, 1.0, 0.0)
    np.divide(z, rho, out=q, where=rho > 0)
    q[k] = 0.0
    return pi, q, rho


def count_fit(w, k, x, y):
    lines = np.diff(y) / np.diff(x)
    intercept = y[:-1] - lines * x[:-1]
    n = k + 1
    m = np.arange(n)
    constraints = n * len(lines)
    ids = np.repeat(m, len(lines))
    index = np.arange(constraints)
    a = ((1 - m[:, None] / w) * intercept).ravel()
    b = ((m[:, None] + 1) / w * (intercept + lines)).ravel()
    b[-len(lines) :] = 0
    entries = np.r_[a, b, np.full(constraints, -1.0)]
    inequalities = coo_matrix(
        (entries, (np.tile(index, 3), np.r_[ids, np.minimum(ids + 1, k), ids + n])),
        shape=(constraints, 2 * n),
    ).tocsc()
    fit = linprog(
        np.r_[np.zeros(n), np.ones(n)],
        A_ub=inequalities,
        b_ub=np.zeros(constraints),
        A_eq=[np.r_[np.ones(n), np.zeros(n)]],
        b_eq=[1.0],
        bounds=[(0, None)] * n + [(None, None)] * n,
        method='highs',
        options={'dual_feasibility_tolerance': 1e-9, 'primal_feasibility_tolerance': 1e-9},
    )
    if not fit.success:
        raise RuntimeError(f'Count LP {w}/{k}: {fit.message}')
    raw = np.maximum(fit.x[:n], 0.0)
    support = np.flatnonzero(raw > 1e-11)
    candidates = []
    for segment in np.split(support, np.flatnonzero(np.diff(support) != 1) + 1):
        mass = raw[segment] / sum(raw[segment])
        pi, q, rho = request_law(w, k, int(segment[0]), mass)
        cost = float(rho @ np.interp(q, x, y))
        candidates.append((cost, pi, q))
    upper, pi, q = min(candidates, key=lambda row: row[0])
    dual = np.maximum(0, -fit.ineqlin.marginals.reshape(n, -1))
    missing = dual.sum(axis=1) == 0
    dual[missing, 0] = 1.0
    dual /= dual.sum(axis=1)[:, None]
    cc = (1 - m / w) * (dual @ intercept)
    cc[1:] += np.arange(1, n) / w * (dual[:-1] @ (intercept + lines))
    gap = upper - float(np.min(cc))
    if not -2e-9 < gap < 1e-6:
        raise RuntimeError(f'Count certificate numerical gap {gap}')
    return q, pi, max(gap, 0.0), upper


@cache
def mu(w, k, r):
    if r == 0:
        return 0.0
    if r == 1:
        return k / w
    m = np.arange(k + 1)
    log_w = gammaln(w + 1) - gammaln(m + 1) - gammaln(w - m + 1) + m * np.log(r / (1 - r))
    weight = np.exp(log_w - log_w.max())
    return float(weight @ m / (w * weight.sum()))


def guard_fit(w, k, width, zero_price, tol=2e-6):
    def price(r):
        return (1 - width(r)) / r if r else zero_price

    low, high = 0.0, 1.0
    # For an interval [a,b], revenue cannot exceed price(a)*mu(b).
    heap = []
    best = 0.0
    best_r = 0.0

    def add(a, b):
        nonlocal best, best_r
        for r in (a, b):
            rev = price(r) * mu(w, k, r)
            if rev > best:
                best, best_r = rev, r
        heapq.heappush(heap, (-price(a) * mu(w, k, b), a, b))

    for a, b in zip(np.linspace(low, high, 33)[:-1], np.linspace(low, high, 33)[1:]):
        add(float(a), float(b))
    while -heap[0][0] > best + tol:
        _, a, b = heapq.heappop(heap)
        mid = (a + b) / 2
        add(a, mid)
        add(mid, b)
    return guard_requests(k, best_r), max(0.0, -heap[0][0] - best), 1 - best


def guard_requests(k, r):
    return np.r_[np.full(k, r), 0.0]


def lower_hull(points):
    hull = []
    for point in points:
        while len(hull) >= 2:
            a, b = hull[-2:]
            if (b[1] - a[1]) * (point[0] - b[0]) < (point[1] - b[1]) * (b[0] - a[0]):
                break
            hull.pop()
        hull.append(point)
    return np.asarray(hull).T


def housing_width(centers, radii):
    def clipped_sum(distances):
        ordered = np.sort(distances)
        prefix = np.r_[0.0, np.cumsum(ordered)]
        i = np.searchsorted(ordered, radii)
        return prefix[i] + radii * (len(ordered) - i)

    return (clipped_sum(centers) + clipped_sum(1.0 - centers)) / len(centers)


def frontier(centers, scores):
    radii = np.unique(np.r_[0.0, scores])
    q = (len(scores) - np.searchsorted(np.sort(scores), radii, side='right')) / len(scores)
    width = housing_width(centers, radii)
    raw = {}
    for risk, cost in zip(q, width, strict=True):
        raw[risk] = min(raw.get(risk, 1.0), cost)
    raw[1.0] = 0.0
    raw[0.0] = min(raw.get(0.0, 1.0), 1.0)
    points = sorted(raw.items())
    empirical_x, empirical_y = lower_hull(points)
    raw_x, raw_y = np.asarray(points).T
    raw[0.0] = 1.0
    x, y = lower_hull(sorted(raw.items()))
    assert np.all(np.diff(x) > 0) and np.all(np.diff(y) <= 1e-12)
    return {
        'raw_x': raw_x,
        'raw_y': raw_y,
        'empirical_x': empirical_x,
        'empirical_y': empirical_y,
        'x': x,
        'y': y,
    }


def fit_reset(w, k, x, y):
    """Fit the exact-terminal bridge on the piecewise-linear planning frontier."""
    value = np.zeros(k + 1)
    table = np.zeros((w + 1, k + 1))
    for remaining in range(1, w + 1):
        old = value.copy()
        value[0] = old[0] + 1
        for m in range(1, min(remaining, k + 1)):
            scores = y + x * old[m - 1] + (1 - x) * old[m]
            best = np.argmin(scores)
            table[remaining, m] = x[best]
            value[m] = scores[best]
        if remaining <= k:
            table[remaining, remaining] = 1.0
            value[remaining] = 0.0
    return table, float(value[k] / w)


def fit_window(w, k, x, y):
    reset, reset_ref = fit_reset(w, k, x, y)
    q, pi, count_gap, count_ref = count_fit(w, k, x, y)
    zero_price = (1 - y[1]) / x[1]
    guard, guard_gap, guard_ref = guard_fit(
        w, k, lambda r: float(np.interp(r, x, y)), zero_price, tol=1e-5
    )
    return {
        'reset': reset,
        'reset_ref': reset_ref,
        'count': q,
        'pi': pi,
        'count_gap': count_gap,
        'count_ref': count_ref,
        'guard': guard,
        'guard_gap': guard_gap,
        'guard_ref': guard_ref,
    }
