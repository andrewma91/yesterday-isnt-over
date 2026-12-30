from bisect import insort
from math import pi, ceil, fsum, isfinite
from controllers.rolling import requests


def reference(W, k):
    target = (k * (W - k)) ** 2
    low, high = 0, k
    while high - low > 1:
        reserve = (low + high) // 2
        if (reserve * W) ** 3 < target:
            low = reserve
        else:
            high = reserve
    return high


def fit(block, k, width):
    W = len(block)
    a = k / W
    h = min(a / 2, (1 - a) / 2, W ** (-1 / 8))
    mid = W // 2
    scores = sorted(s for _, s in block[:mid])

    def estimate(q):
        cut = scores[ceil((1 - q) * mid) - 1]
        return fsum(width(x, cut) for x, _ in block[mid:]) / (W - mid)

    values = [estimate(q) for q in [a - h, a, a + h]]
    return spacing(W, k, h, values)[0]


def spacing(W, k, h, values, floor=True):
    a = k / W
    left, center, right = values
    slope = (left - right) / (2 * h)
    g = ((left - center) + (right - center)) / h**2
    ref = reference(W, k)
    if not (0 < slope and 0 < g and isfinite(slope + g)):
        return ref, True
    d = int((W * pi * pi * g * (a * (1 - a)) ** 2 / (3 * slope)) ** (1 / 3) + 0.5)
    low = 1
    while floor and W * low**24 < ref**24:
        low += 1
    root = int(W ** (1 / 3))
    root += int(root**3 < W)
    high = min(k, (W - 1).bit_length() * root)
    return max(low, min(d, high)), False


def policy(W, k, width, rng, ref=False):
    if not 0 < k < W:
        raise ValueError('need an interior quota')
    start = (pi * pi * k * (1 - k / W) ** 2 / 3) ** (1 / 3)
    old = reference(W, k) if ref else min(k, max(1, int(start + 0.5)))
    pilot = []
    d = old
    group = 0
    while True:
        n = (W - 1).bit_length() if group >= 2 else 1
        if group == 1:
            band = 2 * (min(old, d) // 2)
            controller = requests(W, k - max(old, d) + band, 1, band)
        else:
            controller = requests(W, k, n, d)
        q = next(controller)
        for t in range(n * W):
            position = t % W
            if position == 0:
                scores = []
            numerator = (position + 1) * (q.denominator - q.numerator)
            rank, remainder = divmod(numerator, q.denominator)
            if remainder and rng.randrange(q.denominator) < remainder:
                rank += 1
            cutoff = scores[rank - 1] if 0 < rank <= position else None
            x, score = yield rank, cutoff, d
            miss = rank == 0 or (cutoff is not None and score > cutoff)
            if group == 0:
                pilot.append((x, score))
            insort(scores, score)
            if t + 1 < n * W:
                q = controller.send(int(miss))
        if not group:
            d = fit(pilot, k, width)
        group += 1
