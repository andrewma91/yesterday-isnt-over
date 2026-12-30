from bisect import insort
from math import ceil

import numpy as np

A = 0.10
MARGINAL_PREFIX = 24
METHODS = ('reset', 'guard', 'count', 'finite', 'aci', 'split')


def apply(key, threshold, center):
    if threshold == 'full':
        return 1.0, 0
    if threshold == 'empty':
        return 0.0, 1
    radius = threshold[0]
    width = min(1.0, center + radius) - max(0.0, center - radius)
    return width, int(key > threshold)


def rank_threshold(q, coin, history):
    t = len(history) + 1
    scaled = t * (1.0 - q)
    low = int(np.floor(scaled))
    index = low + int(coin < scaled - low)
    if index == 0:
        return 'empty'
    if index == t:
        return 'full'
    return history[index - 1]


def deploy(scores, centers, w, b, fit, finite, seed):
    n = w * b
    k = round(A * w)
    assert len(scores) >= n
    rng = np.random.default_rng(seed)
    ties = rng.random(n)
    round_coins = rng.random(n)
    init_m = rng.choice(k + 1, p=finite.sine_occupancy) if finite.sine_occupancy is not None else k
    history, split_threshold = [], None
    count = len(METHODS)
    bits = np.zeros((n, count), dtype=np.int8)
    live = np.zeros((n, count), dtype=np.int16)
    widths = np.zeros((n, count))
    full = np.zeros_like(bits)
    rolling = np.zeros(count, dtype=int)
    block = np.zeros(count, dtype=int)
    virtual = A

    for i in range(n):
        local = i % w
        block_id = i // w
        if i >= w:
            rolling -= bits[i - w]
        if local == 0:
            block[:] = 0
        if i == MARGINAL_PREFIX:
            idx = ceil((MARGINAL_PREFIX + 1) * (1 - A))
            split_threshold = 'full' if idx > MARGINAL_PREFIX else history[idx - 1]
        center = float(centers[i])
        key = (float(scores[i]), float(ties[i]))
        reset_q = fit['reset'][w - local, k - block[0]]
        guard_q = fit['guard'][rolling[1]]
        count_q = fit['count'][rolling[2]]
        if finite.tubes is not None:
            finite_q = finite.tubes[block_id][local, block[3]]
        elif i < w:
            finite_q = (init_m - block[3]) / (w - local)
        else:
            finite_q = finite.sine_requests[rolling[3]]
        aci_q = np.clip(virtual, 0.0, 1.0)
        aci_proposal = rank_threshold(aci_q, round_coins[i], history)
        virtual += 0.005 * (A - apply(key, aci_proposal, center)[1])
        at_cap = np.array(
            [
                block[0] == k,
                rolling[1] == k,
                rolling[2] == k,
                rolling[3] == k,
                rolling[4] == k,
                False,
            ]
        )
        q = np.array([reset_q, guard_q, count_q, finite_q, 0.0 if at_cap[4] else aci_q, 0.0])
        assert np.all((q >= 0) & (q <= 1))
        assert np.all(q[at_cap] == 0.0), (i, w, b, q, rolling)
        for j, name in enumerate(METHODS):
            if name == 'split':
                threshold = 'full' if i < MARGINAL_PREFIX else split_threshold
            else:
                threshold = rank_threshold(q[j], round_coins[i], history)
            widths[i, j], bits[i, j] = apply(key, threshold, center)
            full[i, j] = threshold == 'full'
        rolling += bits[i]
        block += bits[i]
        live[i] = rolling
        assert int(block[0]) <= k and np.all(rolling[1:5] <= k)
        if local == w - 1:
            assert block[0] == k
        if i == w - 1 and finite.tubes is None:
            assert block[3] == init_m
        insort(history, key)
    assert len(history) == n
    return {
        name: {
            'width': widths[:, j].mean(),
            'miss_rate': bits[:, j].mean(),
            'full_rate': full[:, j].mean(),
            'peak': live[:, j].max(),
        }
        for j, name in enumerate(METHODS)
    }
