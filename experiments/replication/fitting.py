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
