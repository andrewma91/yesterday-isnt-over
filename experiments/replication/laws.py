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
