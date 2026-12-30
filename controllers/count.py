import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ai_zeros, gammaln, logsumexp

names = ['quadratic', 'exponential', 'cubic', 'rational']
quota = [0.25, 0.125, 0.5, 0.375]


def width(q, f=0):
    if f == 0:
        return 1 - 1.25 * q + q * q / 4
    if f == 1:
        return (np.exp(-2 * q) - np.exp(-2)) / (1 - np.exp(-2))
    if f == 2:
        return (1 - q) ** 3
    return (1 - q) / (1 + 3 * q)


def inverse(s, f):
    if f == 0:
        return 2 * (1.25 - s)
    s = np.maximum(s, 1e-40)
    if f == 1:
        return -np.log(s * (1 - np.exp(-2)) / 2) / 2
    if f == 2:
        return 1 - np.sqrt(s / 3)
    return (2 / np.sqrt(s) - 1) / 3


def constants(f=0):
    a = quota[f]
    v = a * (1 - a)
    r = np.exp(-2 * a) / (1 - np.exp(-2))
    slope = [1.25 - a / 2, 2 * r, 3 * (1 - a) ** 2, 4 / (1 + 3 * a) ** 2][f]
    g = [0.5, 4 * r, 6 * (1 - a), 24 / (1 + 3 * a) ** 3][f]
    scale = np.cbrt(g * (v * slope) ** 2)
    x = np.cbrt(np.pi**2 * g * v * v / (3 * slope))
    count = -ai_zeros(1)[0][0] * np.cbrt(2) * scale
    return count, 1.5 * slope * x, x, scale


def solve(W, k, f=0, tol=1e-14):
    a = k / W
    m = np.arange(k + 1)
    x = m / W
    q = np.minimum(a, (k - m) / np.cbrt(W))
    base = np.log((W - m[:-1]) / m[1:])
    last = np.inf
    for it in range(3000):
        ratio = base + np.log(q[:-1]) - np.log1p(-q[:-1])
        p = np.r_[0, ratio.cumsum()]
        p = np.exp(p - p.max())
        p /= p.sum()
        j = width(q, f)
        cost = (1 - x) * j
        cost[1:] += x[1:] * j[:-1]
        mean = (p * cost).sum()
        if it > 5 and abs(last - mean) < tol:
            return mean - width(a, f), q, p
        last = mean

        # sum from the thinner tail to avoid cancellation near capacity
        err = p * (mean - cost)
        mid = p.argmax()
        flow = err.cumsum()[:-1]
        flow[mid:] = -err[:mid:-1].cumsum()[::-1]
        den = p[:-1] * (1 - x[:-1]) * q[:-1]
        bias = np.divide(flow, den, out=np.zeros(k), where=den > 1e-250)
        q[:-1] = np.clip(inverse(bias, f), 1e-9, 1 - 1e-12)
    raise ArithmeticError('policy iteration stalled')


def guard(W, k):
    a = k / W
    m = np.arange(k + 1)
    base = -gammaln(m + 1) - gammaln(W - m + 1)

    def cost(q):
        z = base + (m - k) * np.log(q / (1 - q))
        full = (1 - a) * np.exp(z[-1] - logsumexp(z))
        return full + (1 - full) * width(q) - width(a)

    best = minimize_scalar(cost, bounds=(0, 1), method='bounded', options={'xatol': 1e-12})
    return best.fun, best.x
