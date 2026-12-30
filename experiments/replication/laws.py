"""Exact score laws for the prespecified robustness cases."""

from bisect import bisect_left, insort

import numpy as np
from scipy.special import ndtr, ndtri

RHO = 0.7
SIGMA = np.sqrt(1 - RHO**2)
CASES = ('iid_q1', 'gradual', 'abrupt', 'ar1', 'discrete_lex', 'discrete_weak', 'linear', 'strong')


def quantile(u, c):
    return (1.0 - c) * u + c * u * u


def inverse(score, c):
    if c == 0.0:
        return np.asarray(score)
    return 2.0 * score / (1.0 - c + np.sqrt((1.0 - c) ** 2 + 4.0 * c * score))


def sample(case, innovation):
    n = len(innovation)
    c = {'linear': 0.0, 'strong': 0.70}.get(case, 0.25)
    shift = np.zeros(n)
    if case == 'gradual':
        shift = np.linspace(0.0, 0.4, n)
    elif case == 'abrupt':
        shift[480:] = 1.0
    state = innovation.copy()
    mean, scale = np.zeros(n), np.ones(n)
    if case == 'ar1':
        for t in range(1, n):
            mean[t] = RHO * state[t - 1]
            state[t] = mean[t] + SIGMA * innovation[t]
        scale[1:] = SIGMA
    u = ndtr(state) ** (1.0 / (1.0 + shift))
    score = quantile(u, c)
    if case.startswith('discrete_'):
        score = np.floor(20 * score) / 20.0
    return {
        'case': case,
        'score': score,
        'shift': shift,
        'mean': mean,
        'scale': scale,
        'u': u,
        'c': c,
    }


def exact_risk(data, tie):
    """True risk at a cutoff after averaging the fresh tie jitter."""
    case, score, c = data['case'], data['score'], data['c']
    cutoff = inverse(score, c)
    if case.startswith('discrete_'):
        right = inverse(np.minimum(score + 0.05, 1.0), c)
        strict = 1.0 - right
        if case == 'discrete_lex':
            strict += (1.0 - tie) * (right - cutoff)
        return np.r_[strict, 1.0, 0.0]
    if case == 'ar1':
        z = ndtri(cutoff)
        tails = ndtr((data['mean'][:, None] - z[None, :]) / data['scale'][:, None])
        return np.c_[tails, np.ones(len(score)), np.zeros(len(score))]
    if case in {'gradual', 'abrupt'}:
        tails = 1.0 - cutoff[None, :] ** (1.0 + data['shift'][:, None])
        return np.c_[tails, np.ones(len(score)), np.zeros(len(score))]
    return np.r_[1.0 - cutoff, 1.0, 0.0]


def oracle_cutoff(data, t, q):
    level = 1.0 - q
    u = level ** (1.0 / (1.0 + data['shift'][t]))
    if data['case'] == 'ar1':
        u = ndtr(data['mean'][t] + data['scale'][t] * ndtri(level))
    return quantile(u, data['c'])


def past_order(scores, ties, weak):
    """Column j gives the j-th strictly prior record, or a literal endpoint."""
    n = len(scores)
    lookup = np.empty((n, n + 1), dtype=np.int16)
    rank = np.empty(n, dtype=np.int16)
    prior = []
    for t, (value, key) in enumerate(zip(scores, ties, strict=True)):
        fresh = (float(value), float(key), t)
        comparator = (float(value), -1.0, -1) if weak else fresh
        rank[t] = bisect_left(prior, comparator) + 1
        lookup[t, 0], lookup[t, t + 1] = n, n + 1
        lookup[t, 1 : t + 1] = [item[2] for item in prior]
        insort(prior, fresh)
    return lookup, rank
