from bisect import insort

import numpy as np


def rank_arrays(scores, centers, seed):
    """Every column is a currently available order-statistic action."""
    N = len(scores)
    coins = np.random.default_rng(seed)
    tie, rounding = coins.random(N), coins.random(N)
    widths, misses = np.empty((N, N + 1)), np.empty((N, N + 1), dtype=np.int8)
    history = []
    for t, (score, center, u) in enumerate(zip(scores, centers, tie, strict=True)):
        key = (float(score), float(u))
        widths[t, 0], misses[t, 0] = 0.0, 1
        widths[t, t + 1], misses[t, t + 1] = 1.0, 0
        if t:
            old = np.asarray(history)
            radius = old[:, 0]
            widths[t, 1 : t + 1] = np.minimum(1.0, center + radius) - np.maximum(
                0.0, center - radius
            )
            misses[t, 1 : t + 1] = (score > radius) | ((score == radius) & (u > old[:, 1]))
        insort(history, key)
    return widths, misses, rounding


def deploy_grid(scores, centers, candidates, seed, w, k):
    """Independent vector replay with literal endpoints, updated after observation."""
    W, K, N = w, k, len(scores)
    widths, misses, coins = rank_arrays(scores, centers, seed)
    ids = list(candidates)
    size = len(ids)
    families = np.array([candidates[key][0] for key in ids])
    cap = np.array([candidates[key][1] for key in ids])
    exact_reset = np.flatnonzero(families == 'reset')
    reset = np.flatnonzero(np.isin(families, ['reset', 'slack']))
    rolling = np.flatnonzero(np.isin(families, ['count', 'guard']))
    aci = np.flatnonzero(families == 'aci')
    reset_table = np.zeros((size, W + 1, K + 1))
    free_request = np.zeros((size, K + 1))
    target, step = np.zeros(size), np.zeros(size)
    for i, identifier in enumerate(ids):
        method, ceiling, rule, target[i], step[i] = candidates[identifier]
        if method in {'reset', 'slack'}:
            reset_table[i, :, : ceiling + 1] = rule
        elif method != 'aci':
            free_request[i] = rule
    virtual, balance, block = target.copy(), np.zeros(size, dtype=int), np.zeros(size, dtype=int)
    bits, live = (np.zeros((N, size), dtype=np.int8) for _ in range(2))
    width = np.zeros((N, size))
    full = np.zeros((N, size), dtype=bool)
    request = np.zeros(size)
    for t in range(N):
        local = t % W
        if t >= W:
            balance -= bits[t - W]
        if local == 0:
            block[:] = 0
        at_cap = balance == cap
        at_cap[reset] = block[reset] == cap[reset]
        request[reset] = reset_table[reset, W - local, cap[reset] - block[reset]]
        request[rolling] = free_request[rolling, balance[rolling]]
        request[aci] = np.clip(virtual[aci], 0.0, 1.0)
        scaled = (t + 1) * (1.0 - request)
        cut = scaled.astype(int)
        cut += coins[t] < scaled - cut
        virtual[aci] += step[aci] * (target[aci] - misses[t, cut[aci]])
        assert np.all(request[at_cap & (families != 'aci')] == 0.0)
        cut[at_cap] = t + 1
        bits[t], width[t] = misses[t, cut], widths[t, cut]
        full[t] = cut == t + 1
        balance += bits[t]
        block += bits[t]
        live[t] = balance
        assert np.all(block[reset] <= cap[reset])
        assert np.all(balance[rolling] <= cap[rolling]) and np.all(balance[aci] <= cap[aci])
        if local == W - 1:
            assert np.array_equal(block[exact_reset], cap[exact_reset])
    return {
        name: {
            'width': width[:, i].mean(),
            'miss_rate': bits[:, i].mean(),
            'full_rate': full[:, i].mean(),
            'peak': live[:, i].max(),
        }
        for i, name in enumerate(ids)
    }


def mix_to_target(development, family, target):
    eligible = {key: val for key, val in development.items() if key.startswith(family + '_')}
    options = []
    for left, a in eligible.items():
        if abs(a['miss_rate'] - target) <= 1.0e-12:
            options.append((a['width'], left, left, 0.0))
        for right, b in eligible.items():
            if a['miss_rate'] < target < b['miss_rate']:
                share = (target - a['miss_rate']) / (b['miss_rate'] - a['miss_rate'])
                options.append(
                    ((1.0 - share) * a['width'] + share * b['width'], left, right, share)
                )
    if not options:
        return None
    cost, left, right, share = min(options)
    return {
        'left': left,
        'right': right,
        'share_right': share,
        'dev_target': target,
        'dev_width': cost,
    }


TARGETS = (0.05, 0.06, 0.07, 0.08)
FAMILIES = ('slack', 'guard', 'count', 'aci')
METRICS = ('width', 'miss_rate', 'full_rate', 'peak')


def slack_reset(w, k, x, y, price):
    rule = np.zeros((w + 1, k + 1))
    value = np.zeros(k + 1)
    step_cost = y + price * x
    for remaining in range(1, w + 1):
        old = value.copy()
        value[0] += 1.0
        for m in range(1, k + 1):
            cost = step_cost + x * old[m - 1] + (1 - x) * old[m]
            best = np.argmin(cost)
            rule[remaining, m] = x[best]
            value[m] = cost[best]
    return rule


def grid(w, k, x, y, fit):
    candidates = {}
    for price in np.r_[0.0, np.geomspace(0.1, 30.0, 41)]:
        candidates[f'slack_{price:.12g}'] = ('slack', k, slack_reset(w, k, x, y, price), 0.0, 0.0)
    for family in ('guard', 'count'):
        for scale in (0.45, 0.60, 0.75, 0.90, 1.0, 1.15, 1.30, 1.60, 2.0):
            candidates[f'{family}_s{scale:g}'] = (
                family,
                k,
                np.minimum(scale * np.asarray(fit[family]), 1.0),
                0.0,
                0.0,
            )
    for q in (0.03, 0.045, 0.06, 0.075, 0.09, 0.105, 0.12, 0.15, 0.2, 0.3):
        candidates[f'guard_q{q:g}'] = ('guard', k, np.r_[np.full(k, q), 0.0], 0.0, 0.0)
    for target in (0.035, 0.045, 0.055, 0.065, 0.075, 0.085, 0.10, 0.12):
        for step in (0.001, 0.005, 0.02, 0.05):
            candidates[f'aci_{target:g}_{step:g}'] = ('aci', k, None, target, step)
    return candidates


def evaluate_mix(results, recipe):
    if recipe is None:
        return None
    a, b = results[recipe['left']], results[recipe['right']]
    weight = recipe['share_right']
    return {
        key: ((1 - weight) * a[key] + weight * b[key]) if key != 'peak' else max(a[key], b[key])
        for key in METRICS
    }
